
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import joblib
import time

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix
)

# =========================================
# 1. Create output directories
# =========================================

output = Path("results/baseline_models")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/baseline")
model_output.mkdir(parents=True, exist_ok=True)

# =========================================
# 2. Load feature definitions
# =========================================

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

target = "failure_next_6h"

# =========================================
# 3. Load training and validation datasets
# =========================================

print("Loading training and validation datasets...")

train = pd.read_parquet(
    "data/splits/train.parquet",
    columns=feature_columns + [target]
)

validation = pd.read_parquet(
    "data/splits/validation.parquet",
    columns=feature_columns + [target]
)

X_train = train[feature_columns].to_numpy(
    dtype=np.float32
)

y_train = train[target].to_numpy()

X_val = validation[feature_columns].to_numpy(
    dtype=np.float32
)

y_val = validation[target].to_numpy()

del train, validation

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nTraining positive rate:", y_train.mean())
print("Validation positive rate:", y_val.mean())

# =========================================
# 4. Define baseline models
# =========================================

models = {

    "Dummy_Classifier": DummyClassifier(
        strategy="prior"
    ),

    "Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=1.0,
            max_iter=3000,
            solver="lbfgs",
            random_state=42
        ))
    ]),

    "Weighted_Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=1.0,
            max_iter=3000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42
        ))
    ])
}

results = []
curve_data = {}

# =========================================
# 5. Evaluation function
# =========================================

def evaluate_model(
    name, y_true, probabilities,
    threshold, training_time
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
        "Average_Precision": average_precision_score(
            y_true, probabilities
        ),
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
        "Training_Time_Seconds": training_time
    }

# =========================================
# 6. Train and evaluate each model
# =========================================

for name, model in models.items():

    print(f"\n{'=' * 50}")
    print("Training:", name)
    print("=" * 50)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds"
    )

    probabilities = model.predict_proba(X_val)[:, 1]

    # Standard classification threshold
    default_result = evaluate_model(
        name,
        y_val,
        probabilities,
        threshold=0.5,
        training_time=training_time
    )

    default_result["Threshold_Type"] = "Default"

    results.append(default_result)

    print("\n--- DEFAULT THRESHOLD RESULTS ---")

    for metric, value in default_result.items():
        print(metric, ":", value)

    # Precision-recall curve
    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            probabilities
        )
    )

    curve_data[name] = {
        "precision": precision,
        "recall": recall,
        "probabilities": probabilities
    }

    # =====================================
    # 7. Optimize classification threshold
    # =====================================

    best_threshold = 0.5

    if name != "Dummy_Classifier":

        f1_scores = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros_like(precision[:-1]),
            where=(
                precision[:-1] + recall[:-1]
            ) > 0
        )

        best_index = np.argmax(f1_scores)

        best_threshold = float(
            thresholds[best_index]
        )

        optimized_result = evaluate_model(
            name,
            y_val,
            probabilities,
            best_threshold,
            training_time
        )

        optimized_result["Threshold_Type"] = (
            "Validation_Optimized"
        )

        results.append(optimized_result)

        print("\n--- OPTIMIZED THRESHOLD RESULTS ---")

        for metric, value in optimized_result.items():
            print(metric, ":", value)

    # =====================================
    # 8. Save trained model
    # =====================================

    joblib.dump(
        model,
        model_output / f"{name}.joblib"
    )

    metadata = {
        "model": name,
        "features": feature_columns,
        "threshold": best_threshold,
        "target": target,
        "prediction_horizon_hours": 6
    }

    with open(
        model_output / f"{name}_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nModel saved successfully!")

# =========================================
# 9. Save performance results
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "baseline_model_results.csv",
    index=False
)

display_columns = [
    "Model",
    "Threshold_Type",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Training_Time_Seconds"
]

print("\n--- FINAL MODEL COMPARISON ---")

print(
    results_df[display_columns]
    .round(6)
    .to_string(index=False)
)

# =========================================
# 10. Precision-recall curves
# =========================================

plt.figure(figsize=(10, 7))

for name, values in curve_data.items():

    ap = average_precision_score(
        y_val,
        values["probabilities"]
    )

    plt.plot(
        values["recall"],
        values["precision"],
        label=f"{name} (AP={ap:.4f})"
    )

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Baseline Model Precision-Recall Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "precision_recall_curves.png",
    dpi=300
)

plt.close()

# =========================================
# 11. ROC curves
# =========================================

plt.figure(figsize=(10, 7))

for name, values in curve_data.items():

    fpr, tpr, _ = roc_curve(
        y_val,
        values["probabilities"]
    )

    auc = roc_auc_score(
        y_val,
        values["probabilities"]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Baseline Model ROC Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "roc_curves.png",
    dpi=300
)

plt.close()

print("\nBaseline model training completed!")
print("Results saved to:", output.resolve())
