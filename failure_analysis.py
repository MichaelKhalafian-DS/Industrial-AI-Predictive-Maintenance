
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

output = Path("results/failure_analysis")
output.mkdir(parents=True, exist_ok=True)

# =========================================
# 1. Load data without test period
# =========================================

df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet"
)

df = df[
    df["timestamp"] < pd.Timestamp("2020-07-01")
].copy()

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

events = events[
    events["start"] < pd.Timestamp("2020-07-01")
]

features = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses"
]

horizons = [1, 3, 6, 12, 24]

# =========================================
# 2. Define reference observations
# =========================================

reference_mask = df["is_failure"].eq(0)

# Exclude known failures and the 24 hours
# preceding each documented event.

for event in events.itertuples(index=False):

    excluded = (
        (df["timestamp"] >=
         event.start - pd.Timedelta(hours=24))
        &
        (df["timestamp"] <= event.end)
    )

    reference_mask &= ~excluded

results = []
coverage = []

# =========================================
# 3. Compare pre-failure behaviour
# =========================================

for event in events.itertuples(index=False):

    print("\n" + "=" * 50)
    print("Analyzing event:", event.event_id)
    print("Failure start:", event.start)
    print("=" * 50)

    # Reference: preceding seven days,
    # excluding the final 24 hours.

    reference = df.loc[
        reference_mask
        &
        (df["timestamp"] >=
         event.start - pd.Timedelta(days=7))
        &
        (df["timestamp"] <
         event.start - pd.Timedelta(hours=24))
    ]

    reference_mean = reference[features].mean()
    reference_std = reference[features].std()

    reference_std = reference_std.replace(0, np.nan)

    print("Reference observations:", len(reference))

    for hours in horizons:

        pre_failure = df.loc[
            (df["timestamp"] >=
             event.start - pd.Timedelta(hours=hours))
            &
            (df["timestamp"] < event.start)
            &
            (df["is_failure"] == 0)
        ]

        expected = hours * 360

        coverage.append({
            "Event": event.event_id,
            "Horizon_hours": hours,
            "Observations": len(pre_failure),
            "Nominal_expected": expected,
            "Nominal_coverage": len(pre_failure) / expected
        })

        print(
            f"\n--- {hours}-HOUR WINDOW ---"
        )

        print("Observations:", len(pre_failure))

        pre_mean = pre_failure[features].mean()

        standardized_difference = (
            (pre_mean - reference_mean)
            / reference_std
        )

        ranked = standardized_difference.reindex(
            standardized_difference.abs()
            .sort_values(ascending=False)
            .index
        )

        print("Top sensor deviations:")
        print(ranked.head(5).round(4))

        for feature in features:

            results.append({
                "Event": event.event_id,
                "Horizon_hours": hours,
                "Feature": feature,
                "Reference_mean": reference_mean[feature],
                "Pre_failure_mean": pre_mean[feature],
                "Standardized_difference":
                    standardized_difference[feature]
            })

# =========================================
# 4. Save statistical results
# =========================================

results_df = pd.DataFrame(results)
coverage_df = pd.DataFrame(coverage)

results_df.to_csv(
    output / "pre_failure_statistics.csv",
    index=False
)

coverage_df.to_csv(
    output / "window_coverage.csv",
    index=False
)

print("\n--- WINDOW COVERAGE ---")
print(coverage_df.round(4).to_string(index=False))

# =========================================
# 5. Plot sensor deviations
# =========================================

for event_id in events["event_id"]:

    event_results = results_df[
        results_df["Event"] == event_id
    ]

    matrix = event_results.pivot(
        index="Feature",
        columns="Horizon_hours",
        values="Standardized_difference"
    )

    matrix = matrix.reindex(columns=horizons)

    plt.figure(figsize=(10, 10))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(
        f"{event_id}: Sensor Deviations Before Failure"
    )

    plt.xlabel("Hours before reported failure")
    plt.ylabel("Sensor")

    plt.tight_layout()

    plt.savefig(
        output / f"{event_id}_sensor_deviations.png",
        dpi=300
    )

    plt.close()

# =========================================
# 6. Compare consistency across events
# =========================================

print("\n--- CROSS-EVENT CONSISTENCY ---")

for hours in horizons:

    comparison = results_df[
        results_df["Horizon_hours"] == hours
    ].pivot(
        index="Feature",
        columns="Event",
        values="Standardized_difference"
    )

    same_direction = (
        (comparison > 0).all(axis=1)
        |
        (comparison < 0).all(axis=1)
    )

    comparison["Same_direction"] = same_direction

    comparison["Mean_absolute_deviation"] = (
        comparison[events["event_id"].tolist()]
        .abs()
        .mean(axis=1)
    )

    comparison = comparison.sort_values(
        "Mean_absolute_deviation",
        ascending=False
    )

    print(f"\n--- {hours}-HOUR CONSISTENCY ---")
    print(comparison.head(10).round(4))

    comparison.to_csv(
        output / f"consistency_{hours}h.csv"
    )

print("\nFailure analysis completed!")
print("Results saved to:", output.resolve())
