
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import json
import time

from pathlib import Path

# =========================================
# 1. Configuration
# =========================================

SEED = 42
SAMPLE_SIZE = 10000

output = Path("results/explainable_ai")
output.mkdir(parents=True, exist_ok=True)

model_path = Path("models/fault_detection")

print("SHAP version:", shap.__version__)

with open("results/features/feature_columns.json") as file:
    features = json.load(file)

# =========================================
# 2. Load validation data only
# =========================================

print("\nLoading validation data...")

validation = pd.read_parquet(
    "data/processed/metropt3_features.parquet",
    filters=[
        ("timestamp", ">=", pd.Timestamp("2020-06-02")),
        ("timestamp", "<", pd.Timestamp("2020-06-30 18:00:00"))
    ]
)

sample = validation.sample(
    n=min(SAMPLE_SIZE, len(validation)),
    random_state=SEED
).reset_index(drop=True)

X = sample[features].astype(np.float32)

y = sample["is_failure"].to_numpy()

print("Explanation sample:", X.shape)
print("Reported failure observations:", y.sum())

# =========================================
# 3. Load saved XGBoost models
# =========================================

models = [
    "Fault_XGBoost",
    "Fault_Weighted_XGBoost"
]

all_importance = []

for name in models:

    print("\n" + "=" * 60)
    print("Explaining:", name)
    print("=" * 60)

    model = xgb.Booster()

    model.load_model(
        model_path / f"{name}.json"
    )

    model.set_param({"device": "cpu"})

    with open(
        model_path / f"{name}_metadata.json"
    ) as file:

        metadata = json.load(file)

    threshold = metadata["threshold"]

    assert features == metadata["features"]

    matrix = xgb.DMatrix(
        X.to_numpy()
    )

    probabilities = model.predict(matrix)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print(
        "Saved boosting rounds:",
        model.num_boosted_rounds()
    )

    # =====================================
    # 4. Calculate Tree SHAP values
    # =====================================

    start = time.perf_counter()

    contributions = model.predict(
        matrix,
        pred_contribs=True
    )

    shap_values = contributions[:, :-1]

    base_values = contributions[:, -1]

    raw_predictions = model.predict(
        matrix,
        output_margin=True
    )

    reconstructed = (
        shap_values.sum(axis=1)
        + base_values
    )

    additivity_error = np.max(
        np.abs(
            raw_predictions - reconstructed
        )
    )

    elapsed = time.perf_counter() - start

    print("SHAP shape:", shap_values.shape)
    print("Calculation time:", elapsed, "seconds")
    print("Maximum additivity error:", additivity_error)

    np.testing.assert_allclose(
        reconstructed,
        raw_predictions,
        rtol=1e-4,
        atol=1e-4
    )

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X.to_numpy(),
        feature_names=features
    )

    # =====================================
    # 5. Global feature importance
    # =====================================

    importance = pd.DataFrame({

        "Feature": features,

        "Mean_Absolute_SHAP":
            np.abs(shap_values).mean(axis=0),

        "Mean_SHAP":
            shap_values.mean(axis=0)

    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance["Model"] = name

    print("\n--- TOP 15 SHAP FEATURES ---")

    print(
        importance.head(15)
        .round(6)
        .to_string(index=False)
    )

    importance.to_csv(
        output / f"{name}_shap_importance.csv",
        index=False
    )

    all_importance.append(importance)

    # =====================================
    # 6. Global SHAP bar plot
    # =====================================

    shap.plots.bar(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(name + " — SHAP Importance")
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # =====================================
    # 7. SHAP beeswarm plot
    # =====================================

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(name + " — SHAP Beeswarm")
    plt.tight_layout()

    plt.savefig(
        output / f"{name}_shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # =====================================
    # 8. Explain individual predictions
    # =====================================

    categories = {

        "True_Positive":
            (y == 1) & (predictions == 1),

        "True_Negative":
            (y == 0) & (predictions == 0),

        "False_Positive":
            (y == 0) & (predictions == 1),

        "False_Negative":
            (y == 1) & (predictions == 0)

    }

    cases = []

    for category, mask in categories.items():

        indices = np.flatnonzero(mask)

        if len(indices) == 0:
            continue

        # Select a representative case
        # near the category's median score.

        median_score = np.median(
            probabilities[indices]
        )

        index = indices[
            np.argmin(
                np.abs(
                    probabilities[indices]
                    - median_score
                )
            )
        ]

        print(f"\n--- {category} ---")
        print("Timestamp:", sample.loc[index, "timestamp"])
        print("Actual label:", y[index])
        print("Prediction:", predictions[index])
        print("Model score:", probabilities[index])

        cases.append({
            "Category": category,
            "Timestamp": sample.loc[index, "timestamp"],
            "Actual": int(y[index]),
            "Prediction": int(predictions[index]),
            "Score": float(probabilities[index])
        })

        shap.plots.waterfall(
            explanation[index],
            max_display=12,
            show=False
        )

        plt.title(name + " — " + category)
        plt.tight_layout()

        plt.savefig(
            output / f"{name}_{category}_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close("all")

    pd.DataFrame(cases).to_csv(
        output / f"{name}_explained_cases.csv",
        index=False
    )

    # =====================================
    # 9. Dependence plots
    # =====================================

    top_features = (
        importance["Feature"].head(3).tolist()
    )

    for feature in top_features:

        shap.plots.scatter(
            explanation[:, feature],
            show=False
        )

        plt.title(name + " — " + feature)
        plt.tight_layout()

        plt.savefig(
            output / f"{name}_{feature}_dependence.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close("all")

    # =====================================
    # 10. Save SHAP values
    # =====================================

    shap_df = pd.DataFrame(
        shap_values,
        columns=features
    )

    shap_df.insert(
        0,
        "timestamp",
        sample["timestamp"]
    )

    shap_df["Actual"] = y
    shap_df["Model_Score"] = probabilities
    shap_df["Base_Value"] = base_values

    shap_df.to_parquet(
        output / f"{name}_shap_values.parquet",
        index=False
    )

# =========================================
# 11. Compare explanations across models
# =========================================

comparison = pd.concat(
    all_importance,
    ignore_index=True
)

comparison.to_csv(
    output / "combined_shap_importance.csv",
    index=False
)

pivot = comparison.pivot(
    index="Feature",
    columns="Model",
    values="Mean_Absolute_SHAP"
)

# Normalize each model's feature importance
normalized = pivot.div(
    pivot.sum(axis=0),
    axis=1
)

normalized["Average_Importance"] = (
    normalized.mean(axis=1)
)

normalized = normalized.sort_values(
    "Average_Importance",
    ascending=False
)

print("\n--- CROSS-MODEL SHAP IMPORTANCE ---")

print(
    normalized.head(15)
    .round(6)
    .to_string()
)

normalized.to_csv(
    output / "normalized_shap_comparison.csv"
)

normalized.drop(
    columns="Average_Importance"
).head(15).iloc[::-1].plot(
    kind="barh",
    figsize=(12, 8)
)

plt.xlabel("Normalized mean absolute SHAP")
plt.title("Cross-Model Feature Importance")
plt.tight_layout()

plt.savefig(
    output / "cross_model_shap_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

print("\nExplainable AI analysis completed!")
print("Results saved to:", output.resolve())
