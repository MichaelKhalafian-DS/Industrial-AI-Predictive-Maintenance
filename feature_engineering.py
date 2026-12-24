
import pandas as pd
import numpy as np
import json
from pathlib import Path

# Load labeled dataset
df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet"
)

output = Path("results/features")
output.mkdir(parents=True, exist_ok=True)

df = df.sort_values("timestamp").reset_index(drop=True)

continuous_features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

binary_features = [
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

windows = [6, 30, 60]

# Store engineered features separately
engineered = {}

groups = df.groupby("segment_id", sort=False)

print("Original dataset shape:", df.shape)

# =========================================
# 1. Pressure difference
# =========================================

print("\nGenerating pressure difference features...")

engineered["pressure_difference"] = (
    df["TP3"] - df["Reservoirs"]
).astype("float32")

engineered["pressure_difference_abs"] = (
    df["TP3"] - df["Reservoirs"]
).abs().astype("float32")

# =========================================
# 2. Rolling statistical features
# =========================================

print("\nGenerating rolling statistics...")

for column in continuous_features:

    print("Processing:", column)

    for window in windows:

        rolling = groups[column].rolling(
            window=window,
            min_periods=window
        )

        engineered[f"{column}_mean_{window}"] = (
            rolling.mean()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

        engineered[f"{column}_std_{window}"] = (
            rolling.std()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

        engineered[f"{column}_min_{window}"] = (
            rolling.min()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

        engineered[f"{column}_max_{window}"] = (
            rolling.max()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

# =========================================
# 3. Lag features and rates of change
# =========================================

print("\nGenerating lag and rate-of-change features...")

for lag in [1, 6, 30]:

    previous_time = groups["timestamp"].shift(lag)

    elapsed_seconds = (
        df["timestamp"] - previous_time
    ).dt.total_seconds()

    elapsed_seconds = elapsed_seconds.where(
        elapsed_seconds > 0
    )

    for column in continuous_features:

        previous = groups[column].shift(lag)

        engineered[f"{column}_lag_{lag}"] = (
            previous.astype("float32")
        )

        engineered[f"{column}_rate_{lag}"] = (
            (df[column] - previous) / elapsed_seconds
        ).astype("float32")

# =========================================
# 4. Binary sensor operating patterns
# =========================================

print("\nGenerating binary sensor features...")

for column in binary_features:

    print("Processing:", column)

    for window in [30, 60]:

        engineered[f"{column}_proportion_{window}"] = (
            groups[column]
            .rolling(window, min_periods=window)
            .mean()
            .reset_index(level=0, drop=True)
            .astype("float32")
        )

    # Detect state changes within each segment
    transitions = groups[column].diff().abs()

    engineered[f"{column}_switches_60"] = (
        transitions
        .groupby(df["segment_id"], sort=False)
        .rolling(60, min_periods=60)
        .sum()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )

# =========================================
# 5. Sampling interval feature
# =========================================

print("\nGenerating sampling interval feature...")

engineered["sampling_interval"] = (
    groups["timestamp"]
    .diff()
    .dt.total_seconds()
    .astype("float32")
)

# =========================================
# 6. Combine all features
# =========================================

print("\nCombining engineered features...")

engineered_df = pd.DataFrame(
    engineered,
    index=df.index
)

df = pd.concat(
    [df, engineered_df],
    axis=1
)

# Explicitly define model input columns
feature_columns = (
    continuous_features
    + binary_features
    + list(engineered.keys())
)

# =========================================
# 7. Validate engineered features
# =========================================

print("\n--- FEATURE ENGINEERING SUMMARY ---")

print("Original sensor features:",
      len(continuous_features + binary_features))

print("Engineered features:", len(engineered))

print("Total model features:", len(feature_columns))

print("Dataset shape:", df.shape)

print("\n--- MISSING FEATURE VALUES ---")

missing = df[feature_columns].isna().sum()

print(
    missing[missing > 0]
    .sort_values(ascending=False)
    .head(20)
)

# =========================================
# 8. Identify complete feature windows
# =========================================

print("\nChecking complete feature windows...")

complete = np.isfinite(
    df[feature_columns].to_numpy(dtype="float32")
).all(axis=1)

print("Complete observations:", complete.sum())

print("Incomplete observations:",
      (~complete).sum())

# Remove observations without sufficient history
model_df = df.loc[complete].copy()

print("\n--- MODEL DATASET SHAPE ---")
print(model_df.shape)

print("\n--- REMAINING TARGET DISTRIBUTION ---")
print(model_df["failure_next_6h"].value_counts())

# =========================================
# 9. Prevent target leakage
# =========================================

forbidden = [
    "timestamp",
    "segment_id",
    "event_id",
    "is_failure",
    "failure_next_6h"
]

assert not any(
    column in feature_columns
    for column in forbidden
)

# =========================================
# 10. Save results
# =========================================

print("\nSaving engineered dataset...")

model_df.to_parquet(
    "data/processed/metropt3_features.parquet",
    index=False,
    compression="snappy"
)

with open(
    output / "feature_columns.json", "w"
) as file:

    json.dump(
        feature_columns,
        file,
        indent=4
    )

feature_summary = pd.DataFrame({
    "Feature": feature_columns,
    "Dtype": [
        str(model_df[column].dtype)
        for column in feature_columns
    ],
    "Mean": [
        model_df[column].mean()
        for column in feature_columns
    ],
    "Std": [
        model_df[column].std()
        for column in feature_columns
    ]
})

feature_summary.to_csv(
    output / "feature_summary.csv",
    index=False
)

print("\n--- FINAL MEMORY USAGE ---")

memory = (
    model_df.memory_usage(deep=True).sum()
    / (1024 ** 2)
)

print(f"{memory:.2f} MB")

print("\nFeature engineering completed successfully!")
