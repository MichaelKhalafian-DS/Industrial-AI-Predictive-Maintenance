
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load preprocessed dataset
df = pd.read_parquet("data/processed/metropt3_cleaned.parquet")

# Create output directory
output = Path("results/figures")
output.mkdir(parents=True, exist_ok=True)

# Visualization settings
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

continuous_features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

binary_features = [
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# Reproducible sample for expensive visualizations
sample = df.sample(n=100000, random_state=42)

# -----------------------------------------
# 1. Sensor distributions
# -----------------------------------------

print("Generating sensor distributions...")

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()

for i, column in enumerate(continuous_features):
    sns.histplot(
        data=sample,
        x=column,
        bins=60,
        ax=axes[i]
    )
    axes[i].set_title(column)

for i in range(len(continuous_features), len(axes)):
    axes[i].set_visible(False)

fig.suptitle(
    "Industrial Sensor Distributions",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(output / "sensor_distributions.png", dpi=300)
plt.close()

# -----------------------------------------
# 2. Correlation heatmap
# -----------------------------------------

print("Generating correlation heatmap...")

features = continuous_features + binary_features
correlation = df[features].corr()

plt.figure(figsize=(15, 12))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Industrial Sensor Correlation Matrix")
plt.tight_layout()
plt.savefig(output / "correlation_heatmap.png", dpi=300)
plt.close()

# -----------------------------------------
# 3. Binary sensor distributions
# -----------------------------------------

print("Generating binary sensor distributions...")

state_one = df[binary_features].mean() * 100
state_zero = 100 - state_one

states = pd.DataFrame({
    "State 0": state_zero,
    "State 1": state_one
})

states.plot(
    kind="barh",
    stacked=True,
    figsize=(12, 7)
)

plt.xlabel("Percentage of observations")
plt.ylabel("Sensor")
plt.title("Binary Sensor Operating States")
plt.xlim(0, 100)
plt.legend()
plt.tight_layout()
plt.savefig(output / "binary_sensor_states.png", dpi=300)
plt.close()

# -----------------------------------------
# 4. Time-series visualization
# -----------------------------------------

print("Generating time-series plots...")

# Aggregate readings into hourly averages
hourly = (
    df.set_index("timestamp")[continuous_features]
    .resample("1h")
    .mean()
)

fig, axes = plt.subplots(
    7, 1,
    figsize=(18, 18),
    sharex=True
)

for i, column in enumerate(continuous_features):
    axes[i].plot(
        hourly.index,
        hourly[column],
        linewidth=0.7
    )
    axes[i].set_ylabel(column)
    axes[i].set_title(column)

fig.suptitle(
    "Industrial Sensor Behaviour Over Time",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(output / "sensor_time_series.png", dpi=300)
plt.close()

# -----------------------------------------
# 5. Box plots
# -----------------------------------------

print("Generating box plots...")

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()

for i, column in enumerate(continuous_features):
    sns.boxplot(
        data=sample,
        y=column,
        ax=axes[i]
    )
    axes[i].set_title(column)

for i in range(len(continuous_features), len(axes)):
    axes[i].set_visible(False)

fig.suptitle(
    "Industrial Sensor Outlier Analysis",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(output / "sensor_boxplots.png", dpi=300)
plt.close()

print("\nAll visualizations generated successfully!")
print("Saved to:", output.resolve())
