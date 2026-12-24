
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# =========================================
# 1. Configuration
# =========================================

source = Path("results/final_evaluation")

output = Path("results/event_evaluation")
output.mkdir(parents=True, exist_ok=True)

MAX_GAP_SECONDS = 60

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

events = events[
    events["start"] >= pd.Timestamp("2020-07-01")
]

model_results = pd.read_csv(
    source / "all_test_results.csv"
)

summary = []
all_episodes = []
event_results = []

# =========================================
# 2. Evaluate each saved model
# =========================================

for row in model_results.itertuples(index=False):

    name = row.Model
    task = row.Task

    print("\n" + "=" * 60)
    print("Evaluating:", name)
    print("=" * 60)

    df = pd.read_parquet(
        source / f"{name}_predictions.parquet"
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    gaps = df["timestamp"].diff().dt.total_seconds()

    # Estimate monitored time without counting
    # large gaps as active monitoring.

    monitored_seconds = gaps[
        (gaps > 0) &
        (gaps <= MAX_GAP_SECONDS)
    ].sum()

    monitored_days = monitored_seconds / 86400

    # =====================================
    # 3. Group consecutive alarm readings
    # =====================================

    new_episode = (
        df["Prediction"].ne(
            df["Prediction"].shift()
        )
        |
        gaps.gt(MAX_GAP_SECONDS)
        |
        gaps.isna()
    )

    df["episode_id"] = new_episode.cumsum()

    alarms = df[df["Prediction"] == 1]

    episodes = alarms.groupby(
        "episode_id"
    ).agg(
        Start=("timestamp", "min"),
        End=("timestamp", "max"),
        Observations=("Prediction", "size"),
        Peak_Score=("Score", "max"),
        True_Positive_Readings=("Actual", "sum")
    ).reset_index()

    episodes["Duration_Minutes"] = (
        episodes["End"] - episodes["Start"]
    ).dt.total_seconds() / 60

    episodes["True_Alarm"] = (
        episodes["True_Positive_Readings"] > 0
    )

    episodes["Model"] = name
    episodes["Task"] = task

    all_episodes.append(episodes)

    true_alarms = int(
        episodes["True_Alarm"].sum()
    )

    false_alarms = int(
        (~episodes["True_Alarm"]).sum()
    )

    # =====================================
    # 4. Evaluate documented events
    # =====================================

    detected_events = 0
    delays = []
    lead_times = []

    for event in events.itertuples(index=False):

        if task == "Fault_Detection":

            window_start = event.start
            window_end = event.end

            window_mask = (
                (df["timestamp"] >= window_start)
                &
                (df["timestamp"] <= window_end)
            )

        else:

            hours = float(
                name.rsplit("_", 1)[-1]
                .replace("h", "")
            )

            window_start = (
                event.start
                - pd.Timedelta(hours=hours)
            )

            window_end = event.start

            window_mask = (
                (df["timestamp"] >= window_start)
                &
                (df["timestamp"] < window_end)
            )

        window = df.loc[
            window_mask & (df["Actual"] == 1)
        ]

        hits = window[
            window["Prediction"] == 1
        ]

        detected = not hits.empty

        delay = np.nan
        lead_time = np.nan
        first_alarm = pd.NaT

        if detected:

            detected_events += 1

            first_alarm = hits[
                "timestamp"
            ].iloc[0]

            if task == "Fault_Detection":

                delay = (
                    first_alarm - event.start
                ).total_seconds() / 60

                delays.append(delay)

            else:

                lead_time = (
                    event.start - first_alarm
                ).total_seconds() / 60

                lead_times.append(lead_time)

        event_results.append({

            "Model": name,
            "Task": task,
            "Event": event.event_id,
            "Failure_Start": event.start,
            "Failure_End": event.end,
            "Detected": detected,
            "First_Positive_Reading": first_alarm,
            "Detection_Delay_Minutes": delay,
            "Warning_Lead_Time_Minutes": lead_time,
            "Eligible_Readings": len(window),
            "Detected_Readings": len(hits)

        })

        print("Event:", event.event_id)
        print("Detected:", detected)
        print("First positive reading:", first_alarm)
        print("Detection delay (minutes):", delay)
        print("Warning lead time (minutes):", lead_time)

    # =====================================
    # 5. Model summary
    # =====================================

    result = {

        "Model": name,
        "Task": task,
        "Monitored_Days": monitored_days,
        "Total_Alarm_Episodes": len(episodes),
        "True_Alarm_Episodes": true_alarms,
        "False_Alarm_Episodes": false_alarms,

        "False_Alarms_Per_Day":
            false_alarms / monitored_days
            if monitored_days > 0 else np.nan,

        "Alarm_Reading_Percentage":
            100 * df["Prediction"].mean(),

        "Events_Detected": detected_events,
        "Total_Events": len(events),

        "Event_Recall":
            detected_events / len(events),

        "Mean_Detection_Delay_Minutes":
            np.mean(delays) if delays else np.nan,

        "Mean_Warning_Lead_Time_Minutes":
            np.mean(lead_times)
            if lead_times else np.nan

    }

    summary.append(result)

    print("\n--- ALARM SUMMARY ---")

    for key, value in result.items():
        print(key, ":", value)

    # =====================================
    # 6. Visualize alarms around each failure
    # =====================================

    for event in events.itertuples(index=False):

        period = df[
            (df["timestamp"] >=
             event.start - pd.Timedelta(hours=12))
            &
            (df["timestamp"] <=
             event.end + pd.Timedelta(hours=12))
        ]

        plt.figure(figsize=(14, 6))

        plt.plot(
            period["timestamp"],
            period["Score"],
            label="Model score",
            linewidth=0.9
        )

        plt.axhline(
            row.Threshold,
            color="orange",
            linestyle="--",
            label="Frozen threshold"
        )

        plt.axvspan(
            event.start,
            event.end,
            color="red",
            alpha=0.15,
            label="Reported failure"
        )

        plt.axvline(
            event.start,
            color="red",
            linestyle="--"
        )

        plt.title(
            f"{name} - Event {event.event_id}"
        )

        plt.xlabel("Timestamp")
        plt.ylabel("Model score")
        plt.legend()
        plt.xticks(rotation=30)
        plt.tight_layout()

        plt.savefig(
            output / f"{name}_{event.event_id}.png",
            dpi=200
        )

        plt.close()

# =========================================
# 7. Save results
# =========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output / "event_evaluation_summary.csv",
    index=False
)

pd.DataFrame(event_results).to_csv(
    output / "individual_event_results.csv",
    index=False
)

pd.concat(
    all_episodes,
    ignore_index=True
).to_csv(
    output / "alarm_episodes.csv",
    index=False
)

print("\n--- FINAL EVENT EVALUATION ---")

columns = [
    "Model",
    "Events_Detected",
    "False_Alarm_Episodes",
    "False_Alarms_Per_Day",
    "Alarm_Reading_Percentage",
    "Mean_Detection_Delay_Minutes",
    "Mean_Warning_Lead_Time_Minutes"
]

print(
    summary_df[columns]
    .round(4)
    .to_string(index=False)
)

# =========================================
# 8. False alarm comparison
# =========================================

ordered = summary_df.sort_values(
    "False_Alarms_Per_Day",
    ascending=False
)

plt.figure(figsize=(12, 8))

plt.barh(
    ordered["Model"],
    ordered["False_Alarms_Per_Day"]
)

plt.xlabel("False alarm episodes per monitored day")
plt.title("Operational False Alarm Comparison")
plt.tight_layout()

plt.savefig(
    output / "false_alarm_comparison.png",
    dpi=300
)

plt.close("all")

print("\nEvent evaluation completed!")
print("Results saved to:", output.resolve())
