
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    accuracy_score,
    precision_recall_curve,
    confusion_matrix
)

# =========================================
# 1. Configuration
# =========================================

SEED = 42
SEQUENCE_LENGTH = 60
TRAIN_STRIDE = 6
BATCH_SIZE = 512
EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

output = Path("results/lstm")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/lstm")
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
# 2. Load chronological data
# =========================================

print("\nLoading dataset...")

df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

df = df.sort_values("timestamp").reset_index(drop=True)

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")
purge = pd.Timedelta(hours=6)

train = df[
    df["timestamp"] < validation_start - purge
].copy().reset_index(drop=True)

validation = df[
    (df["timestamp"] >= validation_start)
    &
    (df["timestamp"] < test_start - purge)
].copy().reset_index(drop=True)

del df

# =========================================
# 3. Standardize sensor readings
# =========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    train[features]
).astype(np.float32)

X_val = scaler.transform(
    validation[features]
).astype(np.float32)

joblib.dump(
    scaler,
    model_output / "scaler.joblib"
)

# =========================================
# 4. Generate valid sequence endpoints
# =========================================

def sequence_endpoints(data, stride):

    endpoints = []

    for _, group in data.groupby(
        "segment_id", sort=False
    ):

        indices = group.index.to_numpy()

        if len(indices) < SEQUENCE_LENGTH:
            continue

        valid = indices[
            SEQUENCE_LENGTH - 1::stride
        ]

        endpoints.append(valid)

    return np.concatenate(endpoints)


train_ends = sequence_endpoints(
    train, TRAIN_STRIDE
)

val_ends = sequence_endpoints(
    validation, 1
)

y_train = train["is_failure"].to_numpy(
    dtype=np.float32
)

y_val = validation["is_failure"].to_numpy(
    dtype=np.float32
)

val_labels = y_val[val_ends]

print("\n--- SEQUENCE INFORMATION ---")

print("Training sequences:", len(train_ends))
print("Validation sequences:", len(val_ends))

print(
    "Positive training sequences:",
    int(y_train[train_ends].sum())
)

print(
    "Positive validation sequences:",
    int(val_labels.sum())
)

print("Sequence length:", SEQUENCE_LENGTH)
print("Features per timestep:", len(features))

assert len(train_ends) > 0
assert len(val_ends) > 0
assert len(np.unique(val_labels)) == 2

# Validate that sequences do not cross gaps
for dataset, ends in [
    (train, train_ends),
    (validation, val_ends)
]:

    segments = dataset["segment_id"].to_numpy()

    assert np.all(
        segments[ends]
        ==
        segments[ends - SEQUENCE_LENGTH + 1]
    )

# =========================================
# 5. Transfer data to GPU
# =========================================

X_train = torch.as_tensor(
    X_train, device=device
)

X_val = torch.as_tensor(
    X_val, device=device
)

y_train = torch.as_tensor(
    y_train, device=device
)

train_ends = torch.as_tensor(
    train_ends,
    dtype=torch.long,
    device=device
)

val_ends_tensor = torch.as_tensor(
    val_ends,
    dtype=torch.long,
    device=device
)

offsets = torch.arange(
    -SEQUENCE_LENGTH + 1,
    1,
    device=device
)

# Build sequences dynamically
def make_batch(data, endpoints):

    indices = (
        endpoints[:, None] + offsets[None, :]
    )

    return data[indices]

# =========================================
# 6. Define LSTM architecture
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

        # Final hidden state of the last layer
        representation = hidden[-1]

        return self.classifier(representation)


model = FaultDetectionLSTM(
    len(features)
).to(device)

print(
    "\nTrainable parameters:",
    sum(p.numel() for p in model.parameters())
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# =========================================
# 7. Validation function
# =========================================

def validate():

    model.eval()

    probabilities = []
    total_loss = 0

    with torch.inference_mode():

        for start in range(
            0, len(val_ends), BATCH_SIZE
        ):

            endpoints = val_ends_tensor[
                start:start + BATCH_SIZE
            ]

            batch = make_batch(
                X_val, endpoints
            )

            labels = torch.as_tensor(
                val_labels[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=device
            ).reshape(-1, 1)

            logits = model(batch)

            loss = criterion(logits, labels)

            total_loss += loss.item() * len(batch)

            probabilities.append(
                torch.sigmoid(logits)
                .cpu().numpy().ravel()
            )

    probabilities = np.concatenate(probabilities)

    ap = average_precision_score(
        val_labels, probabilities
    )

    auc = roc_auc_score(
        val_labels, probabilities
    )

    return (
        total_loss / len(val_ends),
        ap,
        auc,
        probabilities
    )

# =========================================
# 8. Training loop
# =========================================

best_ap = -np.inf
best_weights = None
best_epoch = 0
patience_counter = 0

history = []

training_start = time.perf_counter()

if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

print("\n--- LSTM TRAINING ---")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    model.train()

    order = torch.randperm(
        len(train_ends),
        device=device
    )

    total_loss = 0

    for start in range(
        0, len(order), BATCH_SIZE
    ):

        selected = order[
            start:start + BATCH_SIZE
        ]

        endpoints = train_ends[selected]

        batch = make_batch(
            X_train, endpoints
        )

        targets = y_train[
            endpoints
        ].reshape(-1, 1)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch)

        loss = criterion(logits, targets)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * len(batch)

    train_loss = (
        total_loss / len(train_ends)
    )

    val_loss, ap, auc, _ = validate()

    elapsed = time.perf_counter() - epoch_start

    history.append({
        "Epoch": epoch,
        "Training_Loss": train_loss,
        "Validation_Loss": val_loss,
        "Average_Precision": ap,
        "ROC_AUC": auc,
        "Epoch_Time_Seconds": elapsed
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"AP: {ap:.6f} | "
        f"AUC: {auc:.6f} | "
        f"Time: {elapsed:.2f}s",
        flush=True
    )

    if ap > best_ap + 0.00001:

        best_ap = ap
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
print("Best validation AP:", best_ap)

if device.type == "cuda":

    print(
        "Peak allocated GPU memory:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3, 2
        ),
        "GB"
    )

# =========================================
# 9. Final validation
# =========================================

_, ap, auc, probabilities = validate()

precision, recall, thresholds = (
    precision_recall_curve(
        val_labels, probabilities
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

threshold = float(thresholds[best_index])

predictions = (
    probabilities >= threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    val_labels,
    predictions,
    labels=[0, 1]
).ravel()

result = {
    "Model": "LSTM",
    "Best_Epoch": best_epoch,
    "Threshold": threshold,
    "Accuracy": accuracy_score(
        val_labels, predictions
    ),
    "Precision": precision_score(
        val_labels, predictions,
        zero_division=0
    ),
    "Recall": recall_score(
        val_labels, predictions,
        zero_division=0
    ),
    "F1": f1_score(
        val_labels, predictions,
        zero_division=0
    ),
    "ROC_AUC": auc,
    "Average_Precision": ap,
    "Baseline_AP": float(val_labels.mean()),
    "AP_Lift": ap / val_labels.mean(),
    "True_Positives": tp,
    "False_Positives": fp,
    "True_Negatives": tn,
    "False_Negatives": fn,
    "Training_Time_Seconds": training_time
}

print("\n--- FINAL LSTM RESULTS ---")

for key, value in result.items():
    print(key, ":", value)

pd.DataFrame([result]).to_csv(
    output / "lstm_results.csv",
    index=False
)

# =========================================
# 10. Save trained model
# =========================================

torch.save({

    "model_state_dict": {
        key: value.detach().cpu()
        for key, value
        in model.state_dict().items()
    },

    "input_size": len(features),
    "hidden_size": 64,
    "num_layers": 2,
    "sequence_length": SEQUENCE_LENGTH,
    "best_epoch": best_epoch,
    "threshold": threshold

}, model_output / "lstm.pth")

metadata = {
    "features": features,
    "sequence_length": SEQUENCE_LENGTH,
    "training_stride": TRAIN_STRIDE,
    "hidden_size": 64,
    "num_layers": 2,
    "dense_size": 32,
    "dropout": 0.20,
    "threshold": threshold,
    "target": "is_failure",
    "best_epoch": best_epoch
}

with open(
    model_output / "metadata.json", "w"
) as file:

    json.dump(metadata, file, indent=4)

# Save predictions for later comparison
pd.DataFrame({

    "timestamp":
        validation.iloc[val_ends]["timestamp"].to_numpy(),

    "Actual": val_labels,

    "Score": probabilities,

    "Prediction": predictions

}).to_parquet(
    output / "validation_predictions.parquet",
    index=False
)

# =========================================
# 11. Save learning curves
# =========================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    output / "training_history.csv",
    index=False
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

axes[0].plot(
    history_df["Epoch"],
    history_df["Training_Loss"],
    label="Training loss"
)

axes[0].plot(
    history_df["Epoch"],
    history_df["Validation_Loss"],
    label="Validation loss"
)

axes[0].set_title("LSTM Learning Curves")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(
    history_df["Epoch"],
    history_df["Average_Precision"],
    label="Validation AP"
)

axes[1].axvline(
    best_epoch,
    color="red",
    linestyle="--",
    label="Best epoch"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Average Precision")
axes[1].set_title("LSTM Validation Performance")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    output / "learning_curves.png",
    dpi=300
)

plt.close()

# =========================================
# 12. Precision-recall curve
# =========================================

plt.figure(figsize=(10, 7))

plt.plot(
    recall,
    precision,
    label=f"LSTM AP={ap:.4f}"
)

plt.axhline(
    val_labels.mean(),
    color="gray",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("LSTM Industrial Fault Detection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "precision_recall.png",
    dpi=300
)

plt.close()

print("\nLSTM training completed!")
print("Results saved to:", output.resolve())
