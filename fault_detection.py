
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import json
import time

from pathlib import Path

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

output = Path("results/fault_detection")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/fault_detection")
model_output.mkdir(parents=True, exist_ok=True)

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

target = "is_failure"

# =========================================
# 2. Load dataset
# =========================================

print("Loading dataset...")

df = pd.read_parquet(
    "data/processed/metropt3_features.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")

purge = pd.Timedelta(hours=6)

# Include ongoing failures for this task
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

y_train = train[target].to_numpy()

X_val = validation[feature_columns].to_numpy(
    dtype=np.float32
)

y_val = validation[target].to_numpy()

del df, train, validation

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("Training failures:", y_train.sum())
print("Validation failures:", y_val.sum())

print("Training positive rate:", y_train.mean())
print("Validation positive rate:", y_val.mean())

# =========================================
# 3. Calculate class imbalance
# =========================================

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

ratio = negative / positive

print("Class imbalance ratio:", ratio)

# =========================================
# 4. Define models
# =========================================

parameters = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "device": "cuda",
    "early_stopping_rounds": 30,
    "random_state": 42
}

models = {
    "Fault_XGBoost": xgb.XGBClassifier(
        **parameters,
        scale_pos_weight=1
    ),

    "Fault_Weighted_XGBoost": xgb.XGBClassifier(
        **parameters,
        scale_pos_weight=ratio
    )
}

results = []
curves = {}

# =========================================
# 5. Train and evaluate
# =========================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=25
    )

    training_time = time.perf_counter() - start

    print("Best iteration:", model.best_iteration)

    # Use CPU for prediction on NumPy arrays
    model.set_params(device="cpu")

    probabilities = model.predict_proba(X_val)[:, 1]

    # =====================================
    # 6. Optimize threshold
    # =====================================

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

    ap = average_precision_score(
        y_val, probabilities
    )

    result = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_val, predictions
        ),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_val, probabilities
        ),
        "Average_Precision": ap,
        "Baseline_AP": float(y_val.mean()),
        "AP_Lift": ap / y_val.mean(),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn,
        "Training_Time_Seconds": training_time
    }

    results.append(result)

    print("\n--- VALIDATION RESULTS ---")

    for key, value in result.items():
        print(key, ":", value)

    curves[name] = {
        "precision": precision,
        "recall": recall,
        "ap": ap
    }

    # =====================================
    # 7. Save selected model
    # =====================================

    best_booster = model.get_booster()[
        :model.best_iteration + 1
    ]

    best_booster.save_model(
        model_output / f"{name}.json"
    )

    metadata = {
        "model": name,
        "target": target,
        "threshold": threshold,
        "features": feature_columns,
        "best_iteration": int(model.best_iteration)
    }

    with open(
        model_output / f"{name}_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    # =====================================
    # 8. Confusion matrix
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

    plt.title(name + " — Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # =====================================
    # 9. Feature importance
    # =====================================

    importance_scores = best_booster.get_score(
        importance_type="gain"
    )

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": [
            importance_scores.get(f"f{i}", 0)
            for i in range(len(feature_columns))
        ]
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        output / f"{name}_importance.csv",
        index=False
    )

    print("\n--- TOP 10 FEATURES ---")
    print(importance.head(10).to_string(index=False))

# =========================================
# 10. Save comparison
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "fault_detection_results.csv",
    index=False
)

print("\n--- FINAL MODEL COMPARISON ---")

print(
    results_df.round(6).to_string(index=False)
)

# =========================================
# 11. Precision-recall curves
# =========================================

plt.figure(figsize=(10, 7))

for name, values in curves.items():

    plt.plot(
        values["recall"],
        values["precision"],
        label=f"{name} (AP={values['ap']:.4f})"
    )

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Industrial Fault Detection")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "fault_detection_pr_curves.png",
    dpi=300
)

plt.close()

print("\nFault detection training completed!")
print("Results saved to:", output.resolve())
