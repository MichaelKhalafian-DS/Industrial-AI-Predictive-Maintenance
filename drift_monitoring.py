
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json

from pathlib import Path
from scipy.stats import ks_2samp, wasserstein_distance

# =========================================
# 1. Configuration
# =========================================

output = Path("results/drift_monitoring")
output.mkdir(parents=True, exist_ok=True)

SEED = 42
BINS = 10
EPSILON = 1e-6

features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

features[4] = "Reservoirs"

# =========================================
# 2. Load dataset
# =========================================

print("Loading dataset...")

df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet"
)

df = df.sort_values("timestamp")

# Compare periods without reported failures
normal = df[df["is_failure"] == 0].copy()

normal = normal[
    normal["failure_next_6h"] == 0
]

train = normal[
    normal["timestamp"] <
    pd.Timestamp("2020-06-01 18:00:00")
]

validation = normal[
    (normal["timestamp"] >=
     pd.Timestamp("2020-06-02"))
    &
    (normal["timestamp"] <
     pd.Timestamp("2020-06-30 18:00:00"))
]

test = normal[
    normal["timestamp"] >=
    pd.Timestamp("2020-07-01")
]

print("Reference observations:", len(train))
print("Validation observations:", len(validation))
print("Test observations:", len(test))

# =========================================
# 3. Population Stability Index
# =========================================

def calculate_psi(reference, current):

    reference = np.asarray(reference)
    current = np.asarray(current)

    unique = np.unique(reference)

    # Discrete features
    if len(unique) <= 10:

        categories = np.union1d(
            unique,
            np.unique(current)
        )

        expected = np.array([
            np.mean(reference == value)
            for value in categories
        ])

        actual = np.array([
            np.mean(current == value)
            for value in categories
        ])

    # Continuous features
    else:

        edges = np.unique(
            np.quantile(
                reference,
                np.linspace(0, 1, BINS + 1)
            )
        )

        edges = np.concatenate([
            [-np.inf],
            edges,
            [np.inf]
        ])

        expected = np.histogram(
            reference,
            bins=edges
        )[0] / len(reference)

        actual = np.histogram(
            current,
            bins=edges
        )[0] / len(current)

    expected = np.maximum(expected, EPSILON)
    actual = np.maximum(actual, EPSILON)

    expected /= expected.sum()
    actual /= actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


def drift_status(psi):

    if psi >= 0.25:
        return "High"

    if psi >= 0.10:
        return "Moderate"

    return "Low"


# =========================================
# 4. Compare feature distributions
# =========================================

results = []

for period, current in [
    ("Validation", validation),
    ("Test", test)
]:

    print("\n" + "=" * 60)
    print("Comparing training against:", period)
    print("=" * 60)

    for feature in features:

        reference_values = (
            train[feature].dropna().to_numpy()
        )

        current_values = (
            current[feature].dropna().to_numpy()
        )

        psi = calculate_psi(
            reference_values,
            current_values
        )

        ks = ks_2samp(
            reference_values,
            current_values,
            method="asymp"
        )

        distance = wasserstein_distance(
            reference_values,
            current_values
        )

        reference_std = reference_values.std()

        normalized_distance = (
            distance / reference_std
            if reference_std > 0
            else np.nan
        )

        results.append({

            "Period": period,
            "Feature": feature,

            "Reference_Mean":
                reference_values.mean(),

            "Current_Mean":
                current_values.mean(),

            "Reference_STD":
                reference_std,

            "Current_STD":
                current_values.std(),

            "PSI": psi,

            "KS_Statistic":
                ks.statistic,

            "KS_P_Value":
                ks.pvalue,

            "Wasserstein_Distance":
                distance,

            "Normalized_Wasserstein":
                normalized_distance,

            "Drift_Status":
                drift_status(psi)
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "feature_drift_results.csv",
    index=False
)

for period in ["Validation", "Test"]:

    print(f"\n--- {period.upper()} FEATURE DRIFT ---")

    table = results_df[
        results_df["Period"] == period
    ].sort_values(
        "PSI",
        ascending=False
    )

    print(
        table[
            [
                "Feature",
                "PSI",
                "KS_Statistic",
                "Normalized_Wasserstein",
                "Drift_Status"
            ]
        ].round(6).to_string(index=False)
    )

# =========================================
# 5. PSI heatmap
# =========================================

matrix = results_df.pivot(
    index="Feature",
    columns="Period",
    values="PSI"
)

matrix = matrix[
    ["Validation", "Test"]
].sort_values(
    "Test",
    ascending=False
)

plt.figure(figsize=(9, 10))

sns.heatmap(
    matrix,
    annot=True,
    fmt=".3f",
    cmap="YlOrRd"
)

plt.title("Sensor Distribution Drift")
plt.tight_layout()

plt.savefig(
    output / "feature_drift_heatmap.png",
    dpi=300
)

plt.close()

# =========================================
# 6. Monthly drift monitoring
# =========================================

normal["Month"] = (
    normal["timestamp"]
    .dt.to_period("M")
    .astype(str)
)

monthly_results = []

for month, group in normal.groupby("Month"):

    for feature in features:

        psi = calculate_psi(
            train[feature].dropna().to_numpy(),
            group[feature].dropna().to_numpy()
        )

        monthly_results.append({
            "Month": month,
            "Feature": feature,
            "PSI": psi,
            "Drift_Status": drift_status(psi)
        })

monthly_df = pd.DataFrame(monthly_results)

monthly_df.to_csv(
    output / "monthly_drift.csv",
    index=False
)

monthly_matrix = monthly_df.pivot(
    index="Feature",
    columns="Month",
    values="PSI"
)

plt.figure(figsize=(14, 10))

sns.heatmap(
    monthly_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd"
)

plt.title("Monthly Sensor Drift")
plt.tight_layout()

plt.savefig(
    output / "monthly_drift_heatmap.png",
    dpi=300
)

plt.close()

# =========================================
# 7. Distribution comparisons
# =========================================

top_features = (
    results_df[
        results_df["Period"] == "Test"
    ]
    .sort_values("PSI", ascending=False)
    ["Feature"]
    .head(6)
    .tolist()
)

for feature in top_features:

    plt.figure(figsize=(11, 6))

    for name, dataset in [
        ("Training", train),
        ("Validation", validation),
        ("Test", test)
    ]:

        sample = dataset[feature].sample(
            min(30000, len(dataset)),
            random_state=SEED
        )

        plt.hist(
            sample,
            bins=50,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=name
        )

    plt.xlabel(feature)
    plt.ylabel("Density")
    plt.title(f"Distribution Drift - {feature}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / f"{feature}_distribution.png",
        dpi=300
    )

    plt.close()

# =========================================
# 8. Model performance drift
# =========================================

validation_metrics = {

    "Fault_XGBoost":
        {"AP": 0.8840293493, "F1": 0.8914080816},

    "Fault_Weighted_XGBoost":
        {"AP": 0.9232934289, "F1": 0.8804993731},

    "Standard_MLP":
        {"AP": 0.9071269787, "F1": 0.8594164456},

    "Weighted_MLP":
        {"AP": 0.8199672201, "F1": 0.8500076605},

    "Isolation_Forest":
        {"AP": 0.4808828474, "F1": 0.7936500611},

    "Autoencoder_Optimized":
        {"AP": 0.3474644571, "F1": 0.5556994174},

    "Autoencoder_Normal_99th":
        {"AP": 0.3474644571, "F1": 0.0164810690},

    "LSTM":
        {"AP": 0.9806134773, "F1": 0.9875274281}

}

test_metrics = pd.read_csv(
    "results/final_evaluation/"
    "fault_detection_test_results.csv"
)

performance = []

for row in test_metrics.itertuples(index=False):

    previous = validation_metrics[row.Model]

    performance.append({

        "Model": row.Model,

        "Validation_AP": previous["AP"],

        "Test_AP": row.Average_Precision,

        "AP_Change":
            row.Average_Precision - previous["AP"],

        "Relative_AP_Drop_Percent":
            100 * (
                previous["AP"] - row.Average_Precision
            ) / previous["AP"],

        "Validation_F1": previous["F1"],

        "Test_F1": row.F1,

        "F1_Change":
            row.F1 - previous["F1"]

    })

performance_df = pd.DataFrame(performance)

performance_df.to_csv(
    output / "performance_drift.csv",
    index=False
)

print("\n--- MODEL PERFORMANCE DRIFT ---")

print(
    performance_df.round(6).to_string(index=False)
)

for metric in ["AP", "F1"]:

    performance_df.set_index("Model")[
        [
            f"Validation_{metric}",
            f"Test_{metric}"
        ]
    ].plot(
        kind="barh",
        figsize=(12, 8)
    )

    plt.xlabel(metric)
    plt.title(f"Validation vs Test {metric}")
    plt.xlim(0, 1)
    plt.tight_layout()

    plt.savefig(
        output / f"{metric}_performance_drift.png",
        dpi=300
    )

    plt.close()

# =========================================
# 9. Monthly operating-state drift
# =========================================

monthly_profiles = normal.groupby("Month")[
    features
].mean()

monthly_profiles.to_csv(
    output / "monthly_sensor_profiles.csv"
)

# =========================================
# 10. Monitoring summary
# =========================================

test_drift = results_df[
    results_df["Period"] == "Test"
]

summary = {

    "Features_Monitored": len(features),

    "High_Drift_Features":
        int((test_drift["PSI"] >= 0.25).sum()),

    "Moderate_Drift_Features":
        int(
            (
                (test_drift["PSI"] >= 0.10)
                &
                (test_drift["PSI"] < 0.25)
            ).sum()
        ),

    "Low_Drift_Features":
        int((test_drift["PSI"] < 0.10).sum()),

    "Most_Drifted_Features": top_features,

    "PSI_Thresholds": {
        "Moderate": 0.10,
        "High": 0.25
    },

    "Monitoring_Status": (
        "Drift Warning"
        if (test_drift["PSI"] >= 0.25).any()
        else "No High Drift Detected"
    )
}

with open(
    output / "monitoring_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n--- MONITORING SUMMARY ---")

for key, value in summary.items():
    print(key, ":", value)

plt.close("all")

print("\nDrift monitoring completed!")
print("Results saved to:", output.resolve())
