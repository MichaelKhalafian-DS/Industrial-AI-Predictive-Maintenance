
import pandas as pd
import json
from pathlib import Path

# Load engineered dataset
df = pd.read_parquet(
    "data/processed/metropt3_features.parquet"
)

with open("results/features/feature_columns.json") as file:
    feature_columns = json.load(file)

output = Path("data/splits")
output.mkdir(parents=True, exist_ok=True)

results = Path("results/splits")
results.mkdir(parents=True, exist_ok=True)

# =========================================
# 1. Remove ineligible prediction targets
# =========================================

df = df[df["failure_next_6h"].isin([0, 1])]

print("Eligible observations:", len(df))

# =========================================
# 2. Define chronological boundaries
# =========================================

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")

horizon = pd.Timedelta(hours=6)

# =========================================
# 3. Create chronological partitions
# =========================================

train = df.loc[
    df["timestamp"] < validation_start - horizon
].copy()

validation = df.loc[
    (df["timestamp"] >= validation_start) &
    (df["timestamp"] < test_start - horizon)
].copy()

test = df.loc[
    df["timestamp"] >= test_start
].copy()

# =========================================
# 4. Validate chronological separation
# =========================================

assert train["timestamp"].max() + horizon < validation["timestamp"].min()

assert validation["timestamp"].max() + horizon < test["timestamp"].min()

forbidden = [
    "timestamp",
    "segment_id",
    "event_id",
    "is_failure",
    "failure_next_6h"
]

assert not any(
    col in feature_columns for col in forbidden
)

assert set(feature_columns).issubset(df.columns)

# =========================================
# 5. Analyze and save partitions
# =========================================

summary = []

datasets = {
    "train": train,
    "validation": validation,
    "test": test
}

for name, dataset in datasets.items():

    positive = (
        dataset["failure_next_6h"] == 1
    ).sum()

    negative = (
        dataset["failure_next_6h"] == 0
    ).sum()

    events = sorted(
        dataset.loc[
            dataset["failure_next_6h"] == 1,
            "event_id"
        ].unique().tolist()
    )

    assert positive > 0
    assert negative > 0

    print(f"\n--- {name.upper()} DATASET ---")
    print("Shape:", dataset.shape)
    print("Start:", dataset["timestamp"].min())
    print("End:", dataset["timestamp"].max())
    print("Positive samples:", positive)
    print("Negative samples:", negative)
    print("Positive rate:", round(positive / len(dataset) * 100, 4))
    print("Failure events:", events)
    print("Model features:", len(feature_columns))

    summary.append({
        "Dataset": name,
        "Rows": len(dataset),
        "Positive": positive,
        "Negative": negative,
        "Positive_rate": positive / len(dataset),
        "Events": ", ".join(events)
    })

    dataset.to_parquet(
        output / f"{name}.parquet",
        index=False,
        compression="snappy"
    )

# =========================================
# 6. Save split summary
# =========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    results / "split_summary.csv",
    index=False
)

print("\n--- SPLIT SUMMARY ---")
print(summary_df.to_string(index=False))

print("\nPurged observations:",
      len(df) - len(train) - len(validation) - len(test))

print("\nData splitting completed successfully!")
