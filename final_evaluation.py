
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
import joblib
import json

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)

# =========================================
# 1. Configuration
# =========================================

output = Path("results/final_evaluation")
output.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 4096
TEST_START = pd.Timestamp("2020-07-01")

print("Device:", device)

def load_json(path):
    with open(path) as file:
        return json.load(file)


features = load_json(
    "results/features/feature_columns.json"
)

# =========================================
# 2. Load unseen test data
# =========================================

print("\nLoading held-out test dataset...")

raw = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet",
    filters=[("timestamp", ">=", TEST_START)]
)

engineered = pd.read_parquet(
    "data/processed/metropt3_features.parquet",
    filters=[("timestamp", ">=", TEST_START)]
)

raw = raw.sort_values(
    "timestamp"
).reset_index(drop=True)

engineered = engineered.sort_values(
    "timestamp"
).reset_index(drop=True)

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

test_events = events[
    events["start"] >= TEST_START
]

print("Raw test observations:", len(raw))
print("Engineered test observations:", len(engineered))
print("\nHeld-out events:")
print(test_events.to_string(index=False))

# =========================================
# 3. Neural network architectures
# =========================================

class FaultDetectionMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


class DeepAutoencoder(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )

        self.decoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class FaultDetectionLSTM(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            dropout=0.20,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


def load_network(model, path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model.to(device).eval()


# =========================================
# 4. Evaluation function
# =========================================

results = []
curves = {}
score_tables = {}


def evaluate(name, actual, scores, threshold,
             timestamps, task):

    actual = np.asarray(actual).astype(int)
    scores = np.asarray(scores).ravel()

    assert len(actual) == len(scores)
    assert np.isfinite(scores).all()
    assert len(np.unique(actual)) == 2

    predicted = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    ap = average_precision_score(actual, scores)

    result = {
        "Model": name,
        "Task": task,
        "Observations": len(actual),
        "Threshold": threshold,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(actual, scores),
        "Average_Precision": ap,
        "Baseline_AP": actual.mean(),
        "AP_Lift": ap / actual.mean(),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn
    }

    results.append(result)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for key, value in result.items():
        print(key, ":", value)

    precision, recall, _ = precision_recall_curve(
        actual, scores
    )

    curves[name] = {
        "precision": precision,
        "recall": recall,
        "ap": ap,
        "task": task
    }

    table = pd.DataFrame({
        "timestamp": np.asarray(timestamps),
        "Actual": actual,
        "Score": scores,
        "Prediction": predicted
    })

    table.to_parquet(
        output / f"{name}_predictions.parquet",
        index=False
    )

    score_tables[name] = table


# =========================================
# 5. Align evaluation timestamps
# =========================================

lstm_path = Path("models/lstm")

lstm_meta = load_json(
    lstm_path / "metadata.json"
)

sequence_length = lstm_meta["sequence_length"]

endpoints = []

for _, group in raw.groupby(
    "segment_id", sort=False
):

    indices = group.index.to_numpy()

    if len(indices) >= sequence_length:
        endpoints.append(
            indices[sequence_length - 1:]
        )

endpoints = np.concatenate(endpoints)

valid_timestamps = raw.iloc[
    endpoints
]["timestamp"]

common_timestamps = pd.Index(
    engineered["timestamp"]
).intersection(
    pd.Index(valid_timestamps)
).sort_values()

raw_common = raw.set_index(
    "timestamp"
).loc[common_timestamps].reset_index()

engineered_common = engineered.set_index(
    "timestamp"
).loc[common_timestamps].reset_index()

timestamps = engineered_common["timestamp"]

y_fault = engineered_common[
    "is_failure"
].to_numpy()

assert np.array_equal(
    y_fault,
    raw_common["is_failure"].to_numpy()
)

print(
    "\nCommon fault evaluation observations:",
    len(timestamps)
)

print("Positive observations:", y_fault.sum())

X_engineered = engineered_common[
    features
].to_numpy(dtype=np.float32)

# =========================================
# 6. XGBoost fault detection
# =========================================

for name in [
    "Fault_XGBoost",
    "Fault_Weighted_XGBoost"
]:

    path = Path("models/fault_detection")

    metadata = load_json(
        path / f"{name}_metadata.json"
    )

    assert metadata["features"] == features

    model = xgb.Booster()

    model.load_model(path / f"{name}.json")
    model.set_param({"device": "cpu"})

    scores = model.predict(
        xgb.DMatrix(X_engineered)
    )

    evaluate(
        name,
        y_fault,
        scores,
        metadata["threshold"],
        timestamps,
        "Fault_Detection"
    )

# =========================================
# 7. MLP neural networks
# =========================================

mlp_path = Path("models/mlp")

scaler = joblib.load(
    mlp_path / "scaler.joblib"
)

X_mlp = torch.as_tensor(
    scaler.transform(X_engineered),
    dtype=torch.float32,
    device=device
)

for name in ["Standard_MLP", "Weighted_MLP"]:

    metadata = load_json(
        mlp_path / f"{name}_metadata.json"
    )

    assert metadata["features"] == features

    model = load_network(
        FaultDetectionMLP(len(features)),
        mlp_path / f"{name}.pth"
    )

    scores = []

    with torch.inference_mode():

        for batch in X_mlp.split(BATCH_SIZE):

            scores.append(
                torch.sigmoid(model(batch))
                .cpu().numpy().ravel()
            )

    evaluate(
        name,
        y_fault,
        np.concatenate(scores),
        metadata["threshold"],
        timestamps,
        "Fault_Detection"
    )

del X_mlp

# =========================================
# 8. Isolation Forest
# =========================================

path = Path("models/unsupervised")

metadata = load_json(path / "metadata.json")

scaler = joblib.load(path / "scaler.joblib")

model = joblib.load(
    path / "isolation_forest.joblib"
)

X_isolation = scaler.transform(
    raw_common[metadata["features"]]
).astype(np.float32)

scores = -model.score_samples(X_isolation)

evaluate(
    "Isolation_Forest",
    y_fault,
    scores,
    metadata["threshold"],
    timestamps,
    "Fault_Detection"
)

# =========================================
# 9. Deep Autoencoder
# =========================================

path = Path("models/autoencoder")

metadata = load_json(path / "metadata.json")

scaler = joblib.load(path / "scaler.joblib")

X_autoencoder = torch.as_tensor(
    scaler.transform(
        raw_common[metadata["features"]]
    ),
    dtype=torch.float32,
    device=device
)

model = load_network(
    DeepAutoencoder(len(metadata["features"])),
    path / "deep_autoencoder.pth"
)

scores = []

with torch.inference_mode():

    for batch in X_autoencoder.split(BATCH_SIZE):

        reconstructed = model(batch)

        errors = (
            (batch - reconstructed) ** 2
        ).mean(dim=1)

        scores.append(errors.cpu().numpy())

scores = np.concatenate(scores)

for name, threshold in [

    (
        "Autoencoder_Optimized",
        metadata["optimized_threshold"]
    ),

    (
        "Autoencoder_Normal_99th",
        metadata["normal_threshold"]
    )

]:

    evaluate(
        name,
        y_fault,
        scores,
        threshold,
        timestamps,
        "Fault_Detection"
    )

del X_autoencoder

# =========================================
# 10. LSTM neural network
# =========================================

print("\nRunning LSTM inference...")

scaler = joblib.load(
    lstm_path / "scaler.joblib"
)

X_lstm = torch.as_tensor(
    scaler.transform(
        raw[lstm_meta["features"]]
    ),
    dtype=torch.float32,
    device=device
)

model = load_network(
    FaultDetectionLSTM(
        len(lstm_meta["features"])
    ),
    lstm_path / "lstm.pth"
)

endpoints = pd.Index(
    raw["timestamp"]
).get_indexer(common_timestamps)

assert endpoints.min() >= sequence_length - 1

segments = raw["segment_id"].to_numpy()

assert np.all(
    segments[endpoints] ==
    segments[endpoints - sequence_length + 1]
)

endpoints = torch.as_tensor(
    endpoints,
    dtype=torch.long,
    device=device
)

offsets = torch.arange(
    -sequence_length + 1,
    1,
    device=device
)

scores = []

with torch.inference_mode():

    for batch in endpoints.split(512):

        indices = (
            batch[:, None] + offsets[None, :]
        )

        sequences = X_lstm[indices]

        probabilities = torch.sigmoid(
            model(sequences)
        )

        scores.append(
            probabilities.cpu().numpy().ravel()
        )

evaluate(
    "LSTM",
    y_fault,
    np.concatenate(scores),
    lstm_meta["threshold"],
    timestamps,
    "Fault_Detection"
)

del X_lstm

# =========================================
# 11. Predictive maintenance evaluation
# =========================================

print("\nEvaluating advance failure prediction...")

prediction_test = pd.read_parquet(
    "data/splits/test.parquet"
).sort_values("timestamp").reset_index(drop=True)

prediction_test = prediction_test[
    prediction_test["is_failure"] == 0
].copy()

X_prediction = prediction_test[
    features
].to_numpy(dtype=np.float32)

matrix = xgb.DMatrix(X_prediction)

prediction_timestamps = prediction_test["timestamp"]

for hours in [0.5, 1, 3, 6]:

    path = Path("models/horizons")

    metadata = load_json(
        path / f"xgboost_{hours}h_metadata.json"
    )

    assert metadata["features"] == features

    target = np.zeros(
        len(prediction_test),
        dtype=np.int8
    )

    for event in test_events.itertuples(index=False):

        mask = (
            (
                prediction_timestamps >=
                event.start - pd.Timedelta(hours=hours)
            )
            &
            (prediction_timestamps < event.start)
        )

        target[mask.to_numpy()] = 1

    model = xgb.Booster()

    model.load_model(
        path / f"xgboost_{hours}h.json"
    )

    model.set_param({"device": "cpu"})

    scores = model.predict(matrix)

    evaluate(
        f"Prediction_XGBoost_{hours}h",
        target,
        scores,
        metadata["threshold"],
        prediction_timestamps,
        "Predictive_Maintenance"
    )

# =========================================
# 12. Save final results
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "all_test_results.csv",
    index=False
)

fault_results = results_df[
    results_df["Task"] == "Fault_Detection"
].sort_values(
    "Average_Precision",
    ascending=False
)

prediction_results = results_df[
    results_df["Task"] == "Predictive_Maintenance"
].sort_values(
    "AP_Lift",
    ascending=False
)

fault_results.to_csv(
    output / "fault_detection_test_results.csv",
    index=False
)

prediction_results.to_csv(
    output / "predictive_maintenance_test_results.csv",
    index=False
)

columns = [
    "Model",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "AP_Lift"
]

print("\n--- FINAL FAULT DETECTION LEADERBOARD ---")

print(
    fault_results[columns]
    .round(6)
    .to_string(index=False)
)

print("\n--- FINAL PREDICTIVE MAINTENANCE RESULTS ---")

print(
    prediction_results[columns]
    .round(6)
    .to_string(index=False)
)

# =========================================
# 13. Fault detection comparison plots
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(16, 8)
)

ordered = fault_results.iloc[::-1]

axes[0].barh(
    ordered["Model"],
    ordered["Average_Precision"]
)

axes[0].set_title("Test Average Precision")
axes[0].set_xlim(0, 1)

axes[1].barh(
    ordered["Model"],
    ordered["F1"]
)

axes[1].set_title("Test F1-score")
axes[1].set_xlim(0, 1)

plt.tight_layout()

plt.savefig(
    output / "fault_model_comparison.png",
    dpi=300
)

plt.close()

# =========================================
# 14. Fault precision-recall curves
# =========================================

plt.figure(figsize=(12, 8))

for name, values in curves.items():

    if values["task"] != "Fault_Detection":
        continue

    # Both autoencoder thresholds share one curve
    if name == "Autoencoder_Normal_99th":
        continue

    plt.plot(
        values["recall"],
        values["precision"],
        label=f"{name} (AP={values['ap']:.4f})"
    )

plt.axhline(
    y_fault.mean(),
    color="gray",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Held-Out Fault Detection Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "fault_precision_recall.png",
    dpi=300
)

plt.close()

# =========================================
# 15. Prediction horizon comparison
# =========================================

plt.figure(figsize=(10, 6))

plt.bar(
    prediction_results["Model"],
    prediction_results["AP_Lift"]
)

plt.axhline(
    1,
    color="red",
    linestyle="--",
    label="No-skill baseline"
)

plt.xticks(rotation=25, ha="right")
plt.ylabel("Average Precision Lift")
plt.title("Held-Out Predictive Maintenance")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "prediction_horizon_comparison.png",
    dpi=300
)

plt.close()

# =========================================
# 16. Cleanup
# =========================================

plt.close("all")

if device.type == "cuda":
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

print("\nFinal test evaluation completed!")
print("Results saved to:", output.resolve(), flush=True)
