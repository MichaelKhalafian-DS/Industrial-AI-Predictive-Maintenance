
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import joblib
import json
import time

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

# =========================================
# 1. Configuration
# =========================================

output = Path("results/advanced_models")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/advanced")
model_output.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda"
RANDOM_STATE = 42

print("XGBoost version:", xgb.__version__)
print("Requested XGBoost device:", DEVICE)

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

target = "failure_next_6h"

# =========================================
# 2. Load datasets
# =========================================

print("\nLoading datasets...")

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

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

class_ratio = negative / positive

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Class imbalance ratio:", class_ratio)

# =========================================
# 3. Define model configurations
# =========================================

xgb_parameters = {
    "n_estimators": 500,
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
    "device": DEVICE,
    "early_stopping_rounds": 30,
    "random_state": RANDOM_STATE
}

models = {
    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=20,
        max_features="sqrt",
        max_samples=0.5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1
    ),

    "XGBoost": xgb.XGBClassifier(
        **xgb_parameters,
        scale_pos_weight=1
    ),

    "Weighted_XGBoost": xgb.XGBClassifier(
        **xgb_parameters,
        scale_pos_weight=class_ratio
    )
}

results = []
curves = {}

# =========================================
# 4. Evaluation function
# =========================================

def evaluate(
    name, probabilities, threshold,
    training_time, threshold_type
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Threshold_Type": threshold_type,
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
        "ROC_AUC": roc_auc_score(
            y_val, probabilities
        ),
        "Average_Precision": average_precision_score(
            y_val, probabilities
        ),
        "True_Positives": tp,
        "False_Positives": fp,
        "True_Negatives": tn,
        "False_Negatives": fn,
        "Training_Time_Seconds": training_time
    }

# =========================================
# 5. Train models
# =========================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    start = time.perf_counter()

    if isinstance(model, xgb.XGBClassifier):

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=25
        )

        print("Best iteration:",
              model.best_iteration)

        history = model.evals_result()

        with open(
            output / f"{name}_training_history.json",
            "w"
        ) as file:
            json.dump(history, file, indent=4)

        # Verify actual device configuration
        config = json.loads(
            model.get_booster().save_config()
        )

        print(
            "Actual device:",
            config["learner"]["generic_param"]["device"]
        )

    else:

        model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    # =====================================
    # 6. Generate validation predictions
    # =====================================

    probabilities = model.predict_proba(X_val)[:, 1]

    default_result = evaluate(
        name,
        probabilities,
        0.5,
        training_time,
        "Default"
    )

    results.append(default_result)

    # =====================================
    # 7. Optimize threshold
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
    best_threshold = float(thresholds[best_index])

    optimized_result = evaluate(
        name,
        probabilities,
        best_threshold,
        training_time,
        "Validation_Optimized"
    )

    results.append(optimized_result)

    print("\n--- DEFAULT RESULTS ---")

    for key, value in default_result.items():
        print(key, ":", value)

    print("\n--- OPTIMIZED RESULTS ---")

    for key, value in optimized_result.items():
        print(key, ":", value)

    curves[name] = {
        "precision": precision,
        "recall": recall,
        "ap": average_precision_score(
            y_val, probabilities
        )
    }

    # =====================================
    # 8. Save models
    # =====================================

    if isinstance(model, xgb.XGBClassifier):

        model.save_model(
            model_output / f"{name}.json"
        )

    else:

        joblib.dump(
            model,
            model_output / f"{name}.joblib",
            compress=3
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

    # =====================================
    # 9. Feature importance
    # =====================================

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        output / f"{name}_feature_importance.csv",
        index=False
    )

    print("\n--- TOP 10 FEATURES ---")
    print(importance.head(10).to_string(index=False))

    top_features = importance.head(20)

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_features["Feature"][::-1],
        top_features["Importance"][::-1]
    )

    plt.title(f"{name}: Top 20 Features")
    plt.xlabel("Model feature importance")
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_feature_importance.png",
        dpi=300
    )

    plt.close()

    print("\nModel saved successfully!")

# =========================================
# 10. Save and compare results
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "advanced_model_results.csv",
    index=False
)

baseline = pd.read_csv(
    "results/baseline_models/baseline_model_results.csv"
)

comparison = pd.concat(
    [baseline, results_df],
    ignore_index=True
)

comparison.to_csv(
    output / "all_supervised_model_results.csv",
    index=False
)

display_columns = [
    "Model",
    "Threshold_Type",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Training_Time_Seconds"
]

print("\n--- ALL SUPERVISED MODELS ---")

print(
    comparison[display_columns]
    .round(6)
    .to_string(index=False)
)

# =========================================
# 11. Precision-recall curves
# =========================================

plt.figure(figsize=(11, 7))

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
plt.title("Advanced Model Precision-Recall Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output / "advanced_precision_recall.png",
    dpi=300
)

plt.close()

print("\nAdvanced model training completed!")
print("Results saved to:", output.resolve())
