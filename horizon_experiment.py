
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import json
import time

from pathlib import Path

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

output = Path("results/horizon_experiment")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/horizons")
model_output.mkdir(parents=True, exist_ok=True)

# =========================================
# 1. Load feature definitions
# =========================================

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

# =========================================
# 2. Load data
# =========================================

df = pd.read_parquet(
    "data/processed/metropt3_features.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

events = events[
    events["start"] < pd.Timestamp("2020-07-01")
]

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")

# Keep the same purge period for every experiment
purge = pd.Timedelta(hours=6)

train_mask = (
    (df["timestamp"] < validation_start - purge)
    & (df["is_failure"] == 0)
)

val_mask = (
    (df["timestamp"] >= validation_start)
    & (df["timestamp"] < test_start - purge)
    & (df["is_failure"] == 0)
)

X_train = df.loc[
    train_mask, feature_columns
].to_numpy(dtype=np.float32)

X_val = df.loc[
    val_mask, feature_columns
].to_numpy(dtype=np.float32)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

horizons = [0.5, 1, 3, 6]

results = []
curves = {}

# =========================================
# 3. Train a model for each horizon
# =========================================

for hours in horizons:

    print("\n" + "=" * 60)
    print(f"PREDICTION HORIZON: {hours} HOURS")
    print("=" * 60)

    horizon = pd.Timedelta(hours=hours)

    target = pd.Series(
        0,
        index=df.index,
        dtype="int8"
    )

    for event in events.itertuples(index=False):

        mask = (
            (df["timestamp"] >= event.start - horizon)
            &
            (df["timestamp"] < event.start)
        )

        target.loc[mask] = 1

    y_train = target.loc[train_mask].to_numpy()
    y_val = target.loc[val_mask].to_numpy()

    print("Training positives:", y_train.sum())
    print("Validation positives:", y_val.sum())

    assert y_train.sum() > 0
    assert y_val.sum() > 0

    baseline_ap = float(y_val.mean())

    # Same hyperparameters for every horizon
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        device="cuda",
        random_state=42
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    # CPU inference avoids device mismatch warning
    model.set_params(device="cpu")

    probabilities = model.predict_proba(X_val)[:, 1]

    ap = average_precision_score(
        y_val, probabilities
    )

    auc = roc_auc_score(
        y_val, probabilities
    )

    # =====================================
    # 4. Optimize classification threshold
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

    false_positives = int(
        ((predictions == 1) & (y_val == 0)).sum()
    )

    true_positives = int(
        ((predictions == 1) & (y_val == 1)).sum()
    )

    result = {
        "Horizon_hours": hours,
        "Training_positives": int(y_train.sum()),
        "Validation_positives": int(y_val.sum()),
        "Baseline_AP": baseline_ap,
        "Average_Precision": ap,
        "AP_Lift": ap / baseline_ap,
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
        "Threshold": threshold,
        "False_Positives": false_positives,
        "True_Positives": true_positives,
        "Training_Time_Seconds": training_time
    }

    results.append(result)

    print("\n--- VALIDATION RESULTS ---")

    for key, value in result.items():
        print(key, ":", value)

    curves[hours] = {
        "precision": precision,
        "recall": recall,
        "ap": ap,
        "baseline": baseline_ap
    }

    # =====================================
    # 5. Save model and metadata
    # =====================================

    model.save_model(
        model_output / f"xgboost_{hours}h.json"
    )

    metadata = {
        "features": feature_columns,
        "prediction_horizon_hours": hours,
        "threshold": threshold
    }

    with open(
        model_output / f"xgboost_{hours}h_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

# =========================================
# 6. Save comparison results
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "horizon_comparison.csv",
    index=False
)

print("\n--- FINAL HORIZON COMPARISON ---")

print(
    results_df.round(6).to_string(index=False)
)

# =========================================
# 7. Plot average precision lift
# =========================================

labels = [
    f"{h}h" for h in results_df["Horizon_hours"]
]

plt.figure(figsize=(10, 6))

plt.bar(
    labels,
    results_df["AP_Lift"]
)

plt.axhline(
    y=1,
    color="red",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Prediction horizon")
plt.ylabel("Average Precision Lift")
plt.title("Predictive Performance by Warning Horizon")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "horizon_ap_lift.png",
    dpi=300
)

plt.close()

# =========================================
# 8. Plot precision-recall curves
# =========================================

fig, axes = plt.subplots(
    2, 2, figsize=(13, 10)
)

for ax, hours in zip(axes.flatten(), horizons):

    values = curves[hours]

    ax.plot(
        values["recall"],
        values["precision"],
        label=f"AP = {values['ap']:.5f}"
    )

    ax.axhline(
        y=values["baseline"],
        linestyle="--",
        color="gray",
        label="No-skill baseline"
    )

    ax.set_title(f"{hours}-Hour Prediction")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    output / "horizon_precision_recall.png",
    dpi=300
)

plt.close()

print("\nPrediction horizon experiment completed!")
print("Results saved to:", output.resolve())
