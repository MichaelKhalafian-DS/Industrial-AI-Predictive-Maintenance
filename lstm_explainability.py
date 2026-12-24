
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import json

from pathlib import Path
from captum.attr import IntegratedGradients

# =========================================
# 1. Configuration
# =========================================

SEED = 42
SAMPLE_SIZE = 256
BATCH_SIZE = 32
N_STEPS = 1024

rng = np.random.default_rng(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

output = Path("results/lstm_explainability")
output.mkdir(parents=True, exist_ok=True)

model_path = Path("models/lstm")

print("Device:", device)

# =========================================
# 2. Load saved artifacts
# =========================================

with open(model_path / "metadata.json") as file:
    metadata = json.load(file)

features = metadata["features"]
sequence_length = metadata["sequence_length"]
threshold = metadata["threshold"]

scaler = joblib.load(
    model_path / "scaler.joblib"
)

checkpoint = torch.load(
    model_path / "lstm.pth",
    map_location="cpu",
    weights_only=True
)

# =========================================
# 3. Reconstruct trained architecture
# =========================================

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


model = FaultDetectionLSTM(
    len(features)
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("LSTM loaded successfully.")

# =========================================
# 4. Load validation observations
# =========================================

validation = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet",
    filters=[
        ("timestamp", ">=", pd.Timestamp("2020-06-02")),
        ("timestamp", "<", pd.Timestamp("2020-06-30 18:00:00"))
    ]
)

validation = validation.sort_values(
    "timestamp"
).reset_index(drop=True)

X = scaler.transform(
    validation[features]
).astype(np.float32)

saved = pd.read_parquet(
    "results/lstm/validation_predictions.parquet"
)

saved = saved.merge(
    validation[["timestamp", "segment_id"]]
    .reset_index(),
    on="timestamp",
    how="inner",
    validate="one_to_one"
)

# =========================================
# 5. Select representative predictions
# =========================================

categories = {

    "True_Positive":
        (saved["Actual"] == 1)
        & (saved["Prediction"] == 1),

    "True_Negative":
        (saved["Actual"] == 0)
        & (saved["Prediction"] == 0),

    "False_Positive":
        (saved["Actual"] == 0)
        & (saved["Prediction"] == 1),

    "False_Negative":
        (saved["Actual"] == 1)
        & (saved["Prediction"] == 0)

}

samples = []

for category, mask in categories.items():

    subset = saved.loc[mask].copy()

    if subset.empty:
        continue

    subset = subset.sample(
        min(SAMPLE_SIZE // 4, len(subset)),
        random_state=SEED
    )

    subset["Category"] = category

    samples.append(subset)

sample = pd.concat(
    samples,
    ignore_index=True
)

ends = sample["index"].to_numpy()

offsets = np.arange(
    -sequence_length + 1, 1
)

indices = ends[:, None] + offsets[None, :]

assert indices.min() >= 0

segments = validation["segment_id"].to_numpy()

assert np.all(
    segments[indices] == segments[ends, None]
)

sequences = torch.as_tensor(
    X[indices],
    dtype=torch.float32,
    device=device
)

print("\nExplanation sequences:", sequences.shape)
print(sample["Category"].value_counts())

# =========================================
# 6. Verify reproduced predictions
# =========================================

with torch.inference_mode():

    reproduced_scores = torch.sigmoid(
        model(sequences)
    ).cpu().numpy().ravel()

difference = np.max(
    np.abs(
        reproduced_scores
        - sample["Score"].to_numpy()
    )
)

print("\nMaximum prediction difference:", difference)

np.testing.assert_allclose(
    reproduced_scores,
    sample["Score"].to_numpy(),
    rtol=1e-3,
    atol=1e-5
)

print("Saved model predictions verified.")

# =========================================
# 7. Integrated Gradients
# =========================================

def forward_function(inputs):

    # Native LSTM backward pass in evaluation mode
    with torch.backends.cudnn.flags(enabled=False):

        return torch.sigmoid(model(inputs)).squeeze(-1)


ig = IntegratedGradients(forward_function)

attributions = []
deltas = []

print("\nCalculating temporal attributions...")

for start in range(
    0, len(sequences), BATCH_SIZE
):

    batch = sequences[
        start:start + BATCH_SIZE
    ]

    baseline = torch.zeros_like(batch)

    attribution, delta = ig.attribute(
        batch,
        baselines=baseline,
        n_steps=N_STEPS,
        internal_batch_size=BATCH_SIZE * 8,
        return_convergence_delta=True
    )

    attributions.append(
        attribution.detach().cpu().numpy()
    )

    deltas.append(
        delta.detach().cpu().numpy()
    )

    print(
        f"Processed "
        f"{min(start + BATCH_SIZE, len(sequences))}"
        f"/{len(sequences)} sequences",
        flush=True
    )

attributions = np.concatenate(attributions)
deltas = np.concatenate(deltas)

print("\nAttribution shape:", attributions.shape)

print(
    "Mean absolute convergence delta:",
    np.abs(deltas).mean()
)

print(
    "Maximum absolute convergence delta:",
    np.abs(deltas).max()
)

# =========================================
# 8. Global sensor importance
# =========================================

absolute = np.abs(attributions)

importance = pd.DataFrame({

    "Sensor": features,

    "Mean_Absolute_Attribution":
        absolute.mean(axis=(0, 1))

})

importance["Normalized_Importance"] = (
    importance["Mean_Absolute_Attribution"]
    / importance["Mean_Absolute_Attribution"].sum()
)

importance = importance.sort_values(
    "Normalized_Importance",
    ascending=False
)

print("\n--- LSTM SENSOR IMPORTANCE ---")

print(
    importance.round(6).to_string(index=False)
)

importance.to_csv(
    output / "sensor_importance.csv",
    index=False
)

plt.figure(figsize=(11, 7))

plt.barh(
    importance["Sensor"][::-1],
    importance["Normalized_Importance"][::-1]
)

plt.xlabel("Normalized absolute attribution")
plt.title("LSTM Sensor Importance")
plt.tight_layout()

plt.savefig(
    output / "sensor_importance.png",
    dpi=300
)

plt.close()

# =========================================
# 9. Temporal importance
# =========================================

temporal = absolute.mean(axis=(0, 2))

temporal_df = pd.DataFrame({

    "Timestep": np.arange(
        -sequence_length + 1, 1
    ),

    "Mean_Absolute_Attribution": temporal

})

temporal_df.to_csv(
    output / "temporal_importance.csv",
    index=False
)

plt.figure(figsize=(12, 6))

plt.plot(
    temporal_df["Timestep"],
    temporal_df["Mean_Absolute_Attribution"]
)

plt.xlabel("Historical timestep relative to prediction")
plt.ylabel("Mean absolute attribution")
plt.title("LSTM Temporal Importance")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "temporal_importance.png",
    dpi=300
)

plt.close()

# =========================================
# 10. Sensor-time heatmap
# =========================================

heatmap = absolute.mean(axis=0).T

plt.figure(figsize=(16, 9))

sns.heatmap(
    heatmap,
    yticklabels=features,
    cmap="magma",
    xticklabels=5
)

plt.xlabel("Sequence timestep (oldest to newest)")
plt.ylabel("Sensor")
plt.title("Global LSTM Temporal Attribution")
plt.tight_layout()

plt.savefig(
    output / "global_temporal_heatmap.png",
    dpi=300
)

plt.close()

# =========================================
# 11. Attribution by prediction category
# =========================================

category_results = []

for category in sample["Category"].unique():

    mask = (
        sample["Category"].to_numpy() == category
    )

    category_attr = attributions[mask]

    category_importance = np.abs(
        category_attr
    ).mean(axis=(0, 1))

    table = pd.DataFrame({

        "Category": category,

        "Sensor": features,

        "Mean_Absolute_Attribution":
            category_importance

    })

    table = table.sort_values(
        "Mean_Absolute_Attribution",
        ascending=False
    )

    category_results.append(table)

    print(f"\n--- {category} ---")

    print(
        table.head(5)
        .round(6)
        .to_string(index=False)
    )

    plt.figure(figsize=(16, 8))

    sns.heatmap(
        category_attr.mean(axis=0).T,
        yticklabels=features,
        cmap="coolwarm",
        center=0,
        xticklabels=5
    )

    plt.xlabel("Sequence timestep")
    plt.ylabel("Sensor")
    plt.title(f"LSTM Attribution — {category}")
    plt.tight_layout()

    plt.savefig(
        output / f"{category}_heatmap.png",
        dpi=300
    )

    plt.close()

pd.concat(
    category_results,
    ignore_index=True
).to_csv(
    output / "category_importance.csv",
    index=False
)

# =========================================
# 12. Save attribution artifacts
# =========================================

np.savez_compressed(
    output / "lstm_attributions.npz",
    attributions=attributions,
    convergence_deltas=deltas,
    features=np.array(features)
)

sample["Reproduced_Score"] = reproduced_scores
sample["Convergence_Delta"] = deltas

sample.to_csv(
    output / "explained_sequences.csv",
    index=False
)

print("\nLSTM explainability completed!")
print("Results saved to:", output.resolve())

plt.close("all")

if device.type == "cuda":
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
