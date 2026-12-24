
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import joblib
import json
import time
import copy

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    confusion_matrix
)

# =========================================
# 1. Configuration
# =========================================

SEED = 42
BATCH_SIZE = 4096
EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

output = Path("results/autoencoder")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/autoencoder")
model_output.mkdir(parents=True, exist_ok=True)

features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# =========================================
# 2. Load dataset
# =========================================

print("\nLoading dataset...")

df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")

purge = pd.Timedelta(hours=6)

train = df[
    df["timestamp"] < validation_start - purge
].copy()

validation = df[
    (df["timestamp"] >= validation_start)
    &
    (df["timestamp"] < test_start - purge)
].copy()

# =========================================
# 3. Select presumed normal observations
# =========================================

normal_mask = train["is_failure"].eq(0)

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

for event in events.itertuples(index=False):

    if event.start >= validation_start:
        continue

    excluded = (
        (train["timestamp"] >=
         event.start - pd.Timedelta(hours=24))
        &
        (train["timestamp"] <= event.end)
    )

    normal_mask &= ~excluded

normal = train.loc[normal_mask].copy()

normal = normal.sort_values("timestamp")

# Internal chronological holdout for early stopping
cutoff = int(len(normal) * 0.90)

normal_train = normal.iloc[:cutoff]
normal_holdout = normal.iloc[cutoff:]

print("Normal training rows:", len(normal_train))
print("Normal holdout rows:", len(normal_holdout))
print("External validation rows:", len(validation))

# =========================================
# 4. Standardize sensor features
# =========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    normal_train[features]
).astype(np.float32)

X_holdout = scaler.transform(
    normal_holdout[features]
).astype(np.float32)

X_val = scaler.transform(
    validation[features]
).astype(np.float32)

y_val = validation["is_failure"].to_numpy()

joblib.dump(
    scaler,
    model_output / "scaler.joblib"
)

X_train = torch.as_tensor(
    X_train,
    device=device
)

X_holdout = torch.as_tensor(
    X_holdout,
    device=device
)

X_val = torch.as_tensor(
    X_val,
    device=device
)

# =========================================
# 5. Define autoencoder architecture
# =========================================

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

        latent = self.encoder(x)

        reconstructed = self.decoder(latent)

        return reconstructed


model = DeepAutoencoder(
    len(features)
).to(device)

print(
    "\nTrainable parameters:",
    sum(p.numel() for p in model.parameters())
)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# =========================================
# 6. Reconstruction error function
# =========================================

def reconstruction_errors(data):

    model.eval()

    errors = []

    with torch.no_grad():

        for start in range(
            0, len(data), BATCH_SIZE
        ):

            batch = data[start:start + BATCH_SIZE]

            reconstructed = model(batch)

            error = (
                (batch - reconstructed) ** 2
            ).mean(dim=1)

            errors.append(error.cpu().numpy())

    return np.concatenate(errors)


# =========================================
# 7. Train the autoencoder
# =========================================

best_loss = float("inf")
best_weights = None
best_epoch = 0
patience_counter = 0

history = []

training_start = time.perf_counter()

print("\n--- AUTOENCODER TRAINING ---")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    model.train()

    indices = torch.randperm(
        len(X_train),
        device=device
    )

    total_loss = 0

    for start in range(
        0, len(indices), BATCH_SIZE
    ):

        batch = X_train[
            indices[start:start + BATCH_SIZE]
        ]

        optimizer.zero_grad(set_to_none=True)

        reconstructed = model(batch)

        # Input data is also the training target
        loss = criterion(reconstructed, batch)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * len(batch)

    train_loss = total_loss / len(X_train)

    holdout_errors = reconstruction_errors(
        X_holdout
    )

    holdout_loss = float(holdout_errors.mean())

    epoch_time = time.perf_counter() - epoch_start

    history.append({
        "Epoch": epoch,
        "Training_Loss": train_loss,
        "Normal_Holdout_Loss": holdout_loss,
        "Epoch_Time_Seconds": epoch_time
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Holdout Loss: {holdout_loss:.6f} | "
        f"Time: {epoch_time:.2f}s"
    )

    if holdout_loss < best_loss - 0.000001:

        best_loss = holdout_loss
        best_epoch = epoch

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        patience_counter = 0

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

model.load_state_dict(best_weights)

training_time = (
    time.perf_counter() - training_start
)

print("\nBest epoch:", best_epoch)
print("Best holdout reconstruction loss:", best_loss)

# =========================================
# 8. Calculate anomaly scores
# =========================================

print("\nCalculating reconstruction errors...")

normal_errors = reconstruction_errors(
    X_holdout
)

validation_errors = reconstruction_errors(
    X_val
)

# Label-free threshold from presumed normal data
normal_threshold = float(
    np.quantile(normal_errors, 0.99)
)

ap = average_precision_score(
    y_val,
    validation_errors
)

auc = roc_auc_score(
    y_val,
    validation_errors
)

# =========================================
# 9. Validation-optimized threshold
# =========================================

precision, recall, thresholds = (
    precision_recall_curve(
        y_val,
        validation_errors
    )
)

denominator = precision[:-1] + recall[:-1]

f1_values = np.divide(
    2 * precision[:-1] * recall[:-1],
    denominator,
    out=np.zeros_like(denominator),
    where=denominator > 0
)

best_index = np.argmax(f1_values)

optimized_threshold = float(
    thresholds[best_index]
)

# =========================================
# 10. Evaluate both thresholds
# =========================================

results = []

for threshold_name, threshold in [

    ("Normal_99th_Percentile", normal_threshold),

    ("Validation_Optimized", optimized_threshold)

]:

    predictions = (
        validation_errors >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "Model": "Deep_Autoencoder",
        "Threshold_Type": threshold_name,
        "Threshold": threshold,
        "Best_Epoch": best_epoch,
        "Average_Precision": ap,
        "Baseline_AP": float(y_val.mean()),
        "AP_Lift": ap / y_val.mean(),
        "ROC_AUC": auc,
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn,
        "Training_Time_Seconds": training_time
    }

    results.append(result)

    print(f"\n--- {threshold_name} ---")

    for key, value in result.items():
        print(key, ":", value)

# =========================================
# 11. Sensor-level reconstruction errors
# =========================================

print("\n--- SENSOR RECONSTRUCTION ERRORS ---")

sensor_errors = []

model.eval()

with torch.no_grad():

    for start in range(
        0, len(X_val), BATCH_SIZE
    ):

        batch = X_val[
            start:start + BATCH_SIZE
        ]

        reconstructed = model(batch)

        squared_error = (
            (batch - reconstructed) ** 2
        )

        sensor_errors.append(
            squared_error.cpu().numpy()
        )

sensor_errors = np.concatenate(sensor_errors)

sensor_summary = pd.DataFrame({

    "Sensor": features,

    "No_Reported_Failure_Error":
        sensor_errors[y_val == 0].mean(axis=0),

    "Failure_Error":
        sensor_errors[y_val == 1].mean(axis=0)

})

sensor_summary["Error_Difference"] = (
    sensor_summary["Failure_Error"]
    -
    sensor_summary["No_Reported_Failure_Error"]
)

sensor_summary = sensor_summary.sort_values(
    "Error_Difference",
    ascending=False
)

print(sensor_summary.round(6).to_string(index=False))

sensor_summary.to_csv(
    output / "sensor_reconstruction_errors.csv",
    index=False
)

# =========================================
# 12. Save trained AI model
# =========================================

torch.save({

    "model_state_dict": {
        key: value.detach().cpu()
        for key, value
        in model.state_dict().items()
    },

    "input_size": len(features),
    "latent_size": 4,
    "best_epoch": best_epoch

}, model_output / "deep_autoencoder.pth")

metadata = {
    "features": features,
    "architecture": [15, 64, 32, 4, 32, 64, 15],
    "normal_threshold": normal_threshold,
    "optimized_threshold": optimized_threshold,
    "best_epoch": best_epoch,
    "target": "is_failure"
}

with open(
    model_output / "metadata.json", "w"
) as file:

    json.dump(metadata, file, indent=4)

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "autoencoder_results.csv",
    index=False
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    output / "training_history.csv",
    index=False
)

# =========================================
# 13. Learning curves
# =========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history_df["Epoch"],
    history_df["Training_Loss"],
    label="Training loss"
)

plt.plot(
    history_df["Epoch"],
    history_df["Normal_Holdout_Loss"],
    label="Normal holdout loss"
)

plt.axvline(
    best_epoch,
    color="red",
    linestyle="--",
    label="Best epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Reconstruction loss")
plt.title("Deep Autoencoder Learning Curves")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "learning_curves.png",
    dpi=300
)

plt.close()

# =========================================
# 14. Anomaly score distribution
# =========================================

plot_df = pd.DataFrame({

    "Log_Reconstruction_Error":
        np.log10(validation_errors + 1e-12),

    "Failure": y_val

})

plt.figure(figsize=(12, 6))

sns.histplot(
    data=plot_df,
    x="Log_Reconstruction_Error",
    hue="Failure",
    bins=100,
    stat="density",
    common_norm=False,
    element="step",
    alpha=0.4
)

plt.axvline(
    np.log10(normal_threshold + 1e-12),
    color="black",
    linestyle="--",
    label="Normal threshold"
)

plt.axvline(
    np.log10(optimized_threshold + 1e-12),
    color="red",
    linestyle="--",
    label="Optimized threshold"
)

plt.title("Autoencoder Anomaly Score Distribution")
plt.xlabel("Log10 reconstruction error")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "anomaly_distribution.png",
    dpi=300
)

plt.close()

# =========================================
# 15. Sensor reconstruction error plot
# =========================================

plt.figure(figsize=(12, 8))

plt.barh(
    sensor_summary["Sensor"][::-1],
    sensor_summary["Error_Difference"][::-1]
)

plt.xlabel("Failure minus non-failure reconstruction error")
plt.title("Sensor Contributions to Reconstruction Error")
plt.tight_layout()

plt.savefig(
    output / "sensor_error_contributions.png",
    dpi=300
)

plt.close()

# =========================================
# 16. Precision-recall curve
# =========================================

plt.figure(figsize=(10, 7))

plt.plot(
    recall,
    precision,
    label=f"Autoencoder AP={ap:.4f}"
)

plt.axhline(
    y_val.mean(),
    color="gray",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Deep Learning Anomaly Detection")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "precision_recall.png",
    dpi=300
)

plt.close()

print("\n--- FINAL AUTOENCODER RESULTS ---")

print(
    results_df.round(6).to_string(index=False)
)

print("\nDeep autoencoder training completed!")
print("Results saved to:", output.resolve())
