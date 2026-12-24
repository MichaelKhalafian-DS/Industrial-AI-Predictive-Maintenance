
import pandas as pd
import numpy as np
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Load preprocessed dataset
df = pd.read_parquet(
    "data/processed/metropt3_cleaned.parquet"
)

output = Path("results/labeling")
output.mkdir(parents=True, exist_ok=True)

# =========================================
# 1. Official documented failure events
# =========================================

failures = [
    ("F1", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("F2", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4", "2020-07-15 14:30:00", "2020-07-15 19:00:00")
]

events = pd.DataFrame(
    failures,
    columns=["event_id", "start", "end"]
)

events["start"] = pd.to_datetime(events["start"])
events["end"] = pd.to_datetime(events["end"])
events["failure_type"] = "Air leak"

events.to_csv(
    output / "failure_events.csv",
    index=False
)

# =========================================
# 2. Initialize target variables
# =========================================

df["is_failure"] = np.int8(0)
df["failure_next_6h"] = np.int8(0)
df["event_id"] = "None"

horizon = pd.Timedelta(hours=6)

event_summary = []

# =========================================
# 3. Label failure and pre-failure periods
# =========================================

for event in events.itertuples(index=False):

    failure_mask = (
        (df["timestamp"] >= event.start) &
        (df["timestamp"] <= event.end)
    )

    pre_failure_mask = (
        (df["timestamp"] >= event.start - horizon) &
        (df["timestamp"] < event.start)
    )

    df.loc[failure_mask, "is_failure"] = 1

    df.loc[
        pre_failure_mask,
        "failure_next_6h"
    ] = 1

    df.loc[
        failure_mask | pre_failure_mask,
        "event_id"
    ] = event.event_id

    event_summary.append({
        "Event": event.event_id,
        "Failure_start": event.start,
        "Failure_end": event.end,
        "Failure_rows": failure_mask.sum(),
        "Pre_failure_rows": pre_failure_mask.sum()
    })

# =========================================
# 4. Exclude ongoing failures from prediction
# =========================================

df.loc[
    df["is_failure"] == 1,
    "failure_next_6h"
] = -1

# Exclude final six hours because future
# outcomes beyond the dataset are unavailable

last_timestamp = df["timestamp"].max()

df.loc[
    df["timestamp"] > last_timestamp - horizon,
    "failure_next_6h"
] = -1

# =========================================
# 5. Analyze labeling results
# =========================================

summary = pd.DataFrame(event_summary)

print("\n--- FAILURE EVENT SUMMARY ---")
print(summary.to_string(index=False))

summary.to_csv(
    output / "failure_event_summary.csv",
    index=False
)

print("\n--- FAILURE DETECTION DISTRIBUTION ---")
print(df["is_failure"].value_counts())

print("\n--- FAILURE PREDICTION DISTRIBUTION ---")
print(df["failure_next_6h"].value_counts())

print("\n--- FAILURE PREDICTION PERCENTAGES ---")
print(
    df["failure_next_6h"]
    .value_counts(normalize=True)
    .mul(100)
    .round(4)
)

# =========================================
# 6. Analyze class imbalance
# =========================================

eligible = df[df["failure_next_6h"] != -1]

positive = (
    eligible["failure_next_6h"] == 1
).sum()

negative = (
    eligible["failure_next_6h"] == 0
).sum()

print("\n--- CLASS IMBALANCE ---")
print("Negative samples:", negative)
print("Positive samples:", positive)

if positive > 0:
    print(
        "Negative-to-positive ratio:",
        round(negative / positive, 2)
    )

# =========================================
# 7. Validate target variables
# =========================================

assert len(df) == 1516948

assert df["is_failure"].isin([0, 1]).all()

assert df["failure_next_6h"].isin(
    [-1, 0, 1]
).all()

assert (
    df.loc[
        df["is_failure"] == 1,
        "failure_next_6h"
    ] == -1
).all()

# =========================================
# 8. Save labeled dataset
# =========================================

df.to_parquet(
    "data/processed/metropt3_labeled.parquet",
    index=False
)

print("\nLabeled dataset saved successfully!")
