
import pandas as pd
import numpy as np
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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =========================================
# 1. Configuration
# =========================================

SEED = 42
BATCH_SIZE = 4096
EPOCHS = 50
PATIENCE = 7
LEARNING_RATE = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

print("Training device:", device)

output = Path("results/mlp")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/mlp")
model_output.mkdir(parents=True, exist_ok=True)

# =========================================
# 2. Load datasets
# =========================================

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

target = "is_failure"

print("\nLoading dataset...")

df = pd.read_parquet(
    "data/processed/metropt3_features.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")
purge = pd.Timedelta(hours=6)

train = df[
    df["timestamp"] < validation_start - purge
]

validation = df[
    (df["timestamp"] >= validation_start)
    &
    (df["timestamp"] < test_start - purge)
]

X_train = train[feature_columns].to_numpy(
    dtype=np.float32
)

y_train = train[target].to_numpy(
    dtype=np.float32
)

X_val = validation[feature_columns].to_numpy(
    dtype=np.float32
)

y_val = validation[target].to_numpy(
    dtype=np.float32
)

del df, train, validation

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# =========================================
# 3. Standardize features
# =========================================

print("\nStandardizing features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

joblib.dump(
    scaler,
    model_output / "scaler.joblib"
)

# =========================================
# 4. Convert data to PyTorch tensors
# =========================================

print("\nTransferring data to device...")

X_train_tensor = torch.as_tensor(
    X_train,
    dtype=torch.float32,
    device=device
)

y_train_tensor = torch.as_tensor(
    y_train,
    dtype=torch.float32,
    device=device
).reshape(-1, 1)

X_val_tensor = torch.as_tensor(
    X_val,
    dtype=torch.float32,
    device=device
)

y_val_tensor = torch.as_tensor(
    y_val,
    dtype=torch.float32,
    device=device
).reshape(-1, 1)

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

class_ratio = negative / positive

print("Class imbalance ratio:", class_ratio)

del X_train, X_val

# =========================================
# 5. Define neural network architecture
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


# =========================================
# 6. Validation function
# =========================================

def validate(model, criterion):

    model.eval()

    probabilities = []
    total_loss = 0

    with torch.no_grad():

        for start in range(
            0, len(X_val_tensor), BATCH_SIZE
        ):

            end = start + BATCH_SIZE

            inputs = X_val_tensor[start:end]
            targets = y_val_tensor[start:end]

            logits = model(inputs)

            loss = criterion(logits, targets)

            total_loss += loss.item() * len(inputs)

            probs = torch.sigmoid(logits)

            probabilities.append(
                probs.cpu().numpy().ravel()
            )

    probabilities = np.concatenate(probabilities)

    val_loss = total_loss / len(X_val_tensor)

    ap = average_precision_score(
        y_val, probabilities
    )

    auc = roc_auc_score(
        y_val, probabilities
    )

    return val_loss, ap, auc, probabilities


# =========================================
# 7. Training function
# =========================================

def train_model(name, weighted=False):

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    torch.manual_seed(SEED)

    model = FaultDetectionMLP(
        len(feature_columns)
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

    if weighted:

        pos_weight = torch.tensor(
            [class_ratio],
            dtype=torch.float32,
            device=device
        )

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

    else:

        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_ap = -np.inf
    best_epoch = 0
    best_weights = None
    patience_counter = 0

    history = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    training_start = time.perf_counter()

    # =====================================
    # 8. Training loop
    # =====================================

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.perf_counter()

        model.train()

        indices = torch.randperm(
            len(X_train_tensor),
            device=device
        )

        total_loss = 0

        for start in range(
            0, len(indices), BATCH_SIZE
        ):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            inputs = X_train_tensor[batch_indices]

            targets = y_train_tensor[batch_indices]

            # Clear previous gradients
            optimizer.zero_grad(set_to_none=True)

            # Forward propagation
            logits = model(inputs)

            # Calculate prediction error
            loss = criterion(logits, targets)

            # Backpropagation
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            # Update model parameters
            optimizer.step()

            total_loss += loss.item() * len(inputs)

        train_loss = (
            total_loss / len(X_train_tensor)
        )

        val_loss, ap, auc, _ = validate(
            model, criterion
        )

        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "Epoch": epoch,
            "Training_Loss": train_loss,
            "Validation_Loss": val_loss,
            "Average_Precision": ap,
            "ROC_AUC": auc,
            "Epoch_Time_Seconds": epoch_time
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"AP: {ap:.6f} | "
            f"AUC: {auc:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )

        # =================================
        # 9. Early stopping
        # =================================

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

    # Restore best model
    model.load_state_dict(best_weights)

    training_time = (
        time.perf_counter() - training_start
    )

    print("\nBest epoch:", best_epoch)
    print("Best validation AP:", best_ap)

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(
            f"Peak allocated GPU memory: "
            f"{peak_memory:.2f} GB"
        )

    # =====================================
    # 10. Final validation predictions
    # =====================================

    _, ap, auc, probabilities = validate(
        model, criterion
    )

    precision, recall, thresholds = (
        precision_recall_curve(
            y_val, probabilities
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
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "Model": name,
        "Best_Epoch": best_epoch,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_val, predictions
        ),
        "Precision": precision_score(
            y_val, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions,
            zero_division=0
        ),
        "ROC_AUC": auc,
        "Average_Precision": ap,
        "AP_Lift": ap / y_val.mean(),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn,
        "Training_Time_Seconds": training_time
    }

    print("\n--- FINAL VALIDATION RESULTS ---")

    for key, value in result.items():
        print(key, ":", value)

    # =====================================
    # 11. Save neural network weights
    # =====================================

    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value
                in model.state_dict().items()
            },
            "input_size": len(feature_columns),
            "best_epoch": best_epoch,
            "threshold": threshold
        },
        model_output / f"{name}.pth"
    )

    metadata = {
        "model": name,
        "features": feature_columns,
        "architecture": [
            len(feature_columns),
            256, 128, 64, 1
        ],
        "dropout": [0.30, 0.25, 0.20],
        "threshold": threshold,
        "target": target,
        "weighted_loss": weighted,
        "best_epoch": best_epoch
    }

    with open(
        model_output / f"{name}_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    # =====================================
    # 12. Save training history
    # =====================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        output / f"{name}_training_history.csv",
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

    axes[0].set_title("Learning Curves")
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
        linestyle="--",
        color="red",
        label="Best epoch"
    )

    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Average Precision")
    axes[1].legend()

    fig.suptitle(name)
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_learning_curves.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 13. Confusion matrix
    # =====================================

    ConfusionMatrixDisplay.from_predictions(
        y_val,
        predictions,
        labels=[0, 1],
        display_labels=[
            "No reported failure",
            "Reported failure"
        ],
        cmap="Blues",
        values_format="d"
    )

    plt.title(name)
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return result, precision, recall


# =========================================
# 14. Train both neural networks
# =========================================

results = []
curves = {}

for name, weighted in [
    ("Standard_MLP", False),
    ("Weighted_MLP", True)
]:

    result, precision, recall = train_model(
        name,
        weighted=weighted
    )

    results.append(result)

    curves[name] = {
        "precision": precision,
        "recall": recall,
        "ap": result["Average_Precision"]
    }

    if device.type == "cuda":
        torch.cuda.empty_cache()

# =========================================
# 15. Save model comparison
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "mlp_model_results.csv",
    index=False
)

print("\n--- NEURAL NETWORK COMPARISON ---")

print(
    results_df.round(6).to_string(index=False)
)

# =========================================
# 16. Precision-recall curves
# =========================================

plt.figure(figsize=(10, 7))

for name, values in curves.items():

    plt.plot(
        values["recall"],
        values["precision"],
        label=f"{name} (AP={values['ap']:.4f})"
    )

plt.axhline(
    y_val.mean(),
    color="gray",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Deep Learning Fault Detection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "mlp_precision_recall.png",
    dpi=300
)

plt.close()

print("\nNeural network training completed!")
print("Results saved to:", output.resolve())
