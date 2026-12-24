
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Load dataset
df = pd.read_csv("data/raw/MetroPT3(AirCompressor).csv")

# 1. Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"])

# 2. Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 3. Sort observations chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# 4. Check duplicates
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

print("\n--- DUPLICATE TIMESTAMPS ---")
print(df["timestamp"].duplicated().sum())

# 5. Define sensor groups
continuous_features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current"
]

binary_features = [
    "COMP", "DV_eletric", "Towers", "MPG",
    "LPS", "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# 6. Validate and optimize binary features
print("\n--- BINARY FEATURE VALIDATION ---")

for column in binary_features:
    print(column, df[column].unique())

    if df[column].isin([0, 1]).all():
        df[column] = df[column].astype("int8")

# 7. Analyze the recording period
print("\n--- RECORDING PERIOD ---")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())
print("Duration:", df["timestamp"].max() - df["timestamp"].min())

# 8. Analyze sampling intervals
time_diff = df["timestamp"].diff().dt.total_seconds()

print("\n--- SAMPLING INTERVAL STATISTICS ---")
print(time_diff.describe())

print("\n--- MOST COMMON SAMPLING INTERVALS ---")
print(time_diff.value_counts().head(10))

# 9. Investigate recording gaps
print("\n--- RECORDING GAPS ---")
print("Gaps greater than 60 seconds:", (time_diff > 60).sum())
print("Gaps greater than 1 hour:", (time_diff > 3600).sum())
print("Largest gap in seconds:", time_diff.max())

# 10. Check optimized dataset
print("\n--- UPDATED DATASET INFORMATION ---")
df.info()

from pathlib import Path

# 11. Create continuous recording segments
df["segment_id"] = (time_diff > 60).cumsum()

print("\n--- RECORDING SEGMENTS ---")
print("Total segments:", df["segment_id"].nunique())

segment_sizes = df.groupby("segment_id").size()

print("\n--- SEGMENT SIZE STATISTICS ---")
print(segment_sizes.describe())

# 12. Create processed data directory
Path("data/processed").mkdir(parents=True, exist_ok=True)

# 13. Save preprocessed dataset
df.to_parquet(
    "data/processed/metropt3_cleaned.parquet",
    index=False
)

print("\nPreprocessed dataset saved successfully!")