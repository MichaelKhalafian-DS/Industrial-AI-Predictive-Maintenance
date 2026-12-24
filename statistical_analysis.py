
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Load processed data
df = pd.read_parquet("data/processed/metropt3_cleaned.parquet")

output = Path("results/statistics")
output.mkdir(parents=True, exist_ok=True)

continuous_features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

binary_features = [
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

features = continuous_features + binary_features

# =========================================
# 1. Highly correlated features
# =========================================

print("\n--- HIGHLY CORRELATED FEATURES ---")

correlation = df[features].corr()

pairs = []

for i in range(len(features)):
    for j in range(i + 1, len(features)):

        value = correlation.iloc[i, j]

        if abs(value) >= 0.90:
            pairs.append({
                "Feature_1": features[i],
                "Feature_2": features[j],
                "Correlation": value
            })

high_corr = pd.DataFrame(pairs)

high_corr = high_corr.sort_values(
    "Correlation",
    key=lambda x: x.abs(),
    ascending=False
)

print(high_corr.to_string(index=False))

high_corr.to_csv(
    output / "high_correlations.csv",
    index=False
)

# =========================================
# 2. Distribution statistics
# =========================================

print("\n--- DISTRIBUTION STATISTICS ---")

distribution_stats = pd.DataFrame({
    "Mean": df[continuous_features].mean(),
    "Median": df[continuous_features].median(),
    "Std": df[continuous_features].std(),
    "Skewness": df[continuous_features].skew(),
    "Kurtosis": df[continuous_features].kurt()
})

print(distribution_stats.round(4))

distribution_stats.to_csv(
    output / "distribution_statistics.csv"
)

# =========================================
# 3. Pressure difference analysis
# =========================================

print("\n--- PRESSURE DIFFERENCE ANALYSIS ---")

df["pressure_difference"] = (
    df["TP3"] - df["Reservoirs"]
)

print(df["pressure_difference"].describe())

plt.figure(figsize=(12, 6))

sns.histplot(
    df["pressure_difference"].sample(
        100000, random_state=42
    ),
    bins=100
)

plt.title("TP3 and Reservoir Pressure Difference")
plt.xlabel("Pressure difference")
plt.tight_layout()

plt.savefig(
    output / "pressure_difference.png",
    dpi=300
)

plt.close()

# =========================================
# 4. Sensor behavior by compressor state
# =========================================

print("\n--- SENSOR STATISTICS BY COMP STATE ---")

state_stats = df.groupby("COMP")[
    continuous_features
].agg(["mean", "std", "median"])

print(state_stats.round(4))

state_stats.to_csv(
    output / "compressor_state_statistics.csv"
)

sample = df.sample(100000, random_state=42)

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=sample,
    x="COMP",
    y="Motor_current"
)

plt.title("Motor Current by Compressor State")
plt.xlabel("COMP state")
plt.ylabel("Motor current")
plt.tight_layout()

plt.savefig(
    output / "motor_current_by_state.png",
    dpi=300
)

plt.close()

# =========================================
# 5. Monthly sensor statistics
# =========================================

print("\n--- MONTHLY SENSOR MEANS ---")

monthly = (
    df.set_index("timestamp")[continuous_features]
    .resample("MS")
    .mean()
)

print(monthly.round(4))

monthly.to_csv(
    output / "monthly_sensor_means.csv"
)

# =========================================
# 6. Binary state transitions
# =========================================

print("\n--- BINARY STATE TRANSITIONS ---")

transition_results = []

for column in binary_features:

    difference = df.groupby("segment_id")[column].diff()

    transitions = difference.abs().eq(1).sum()

    zero_to_one = difference.eq(1).sum()
    one_to_zero = difference.eq(-1).sum()

    transition_results.append({
        "Sensor": column,
        "Total_transitions": transitions,
        "Zero_to_one": zero_to_one,
        "One_to_zero": one_to_zero
    })

transition_df = pd.DataFrame(transition_results)

print(transition_df.to_string(index=False))

transition_df.to_csv(
    output / "state_transitions.csv",
    index=False
)

print("\nStatistical analysis completed successfully!")
print("Results saved to:", output.resolve())
