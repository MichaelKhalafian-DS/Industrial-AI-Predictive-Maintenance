
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json

from pathlib import Path

# =========================================
# 1. Dashboard configuration
# =========================================

st.set_page_config(
    page_title="Industrial AI Monitoring",
    page_icon="⚙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.2);
    padding: 18px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =========================================
# 2. Load saved project results
# =========================================

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_parquet(path):
    return pd.read_parquet(path)


@st.cache_data
def load_json(path):
    with open(path) as file:
        return json.load(file)


@st.cache_data
def load_sensor_data():

    df = pd.read_parquet(
        ROOT / "data/processed/metropt3_labeled.parquet"
    )

    return df.sort_values("timestamp")


fault_results = load_csv(
    RESULTS / "final_evaluation/"
    "fault_detection_test_results.csv"
)

prediction_results = load_csv(
    RESULTS / "final_evaluation/"
    "predictive_maintenance_test_results.csv"
)

event_results = load_csv(
    RESULTS / "event_evaluation/"
    "event_evaluation_summary.csv"
)

individual_events = load_csv(
    RESULTS / "event_evaluation/"
    "individual_event_results.csv"
)

drift_results = load_csv(
    RESULTS / "drift_monitoring/"
    "feature_drift_results.csv"
)

performance_drift = load_csv(
    RESULTS / "drift_monitoring/"
    "performance_drift.csv"
)

monitoring = load_json(
    RESULTS / "drift_monitoring/"
    "monitoring_summary.json"
)

failure_events = load_csv(
    RESULTS / "labeling/failure_events.csv"
)

failure_events["start"] = pd.to_datetime(
    failure_events["start"]
)

failure_events["end"] = pd.to_datetime(
    failure_events["end"]
)

features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# =========================================
# 3. Sidebar navigation
# =========================================

st.sidebar.title("⚙️ Industrial AI")

st.sidebar.caption(
    "MetroPT-3 Predictive Maintenance"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Sensor Monitoring",
        "Fault Detection",
        "Predictive Maintenance",
        "Alarm Evaluation",
        "Anomaly Detection",
        "Explainable AI",
        "Drift Monitoring",
        "Historical Replay",
        "Project Information"
    ]
)

st.sidebar.divider()

st.sidebar.warning(
    "Research prototype — not validated "
    "for production deployment."
)

st.sidebar.caption(
    "Historical data | February–September 2020"
)

# =========================================
# 4. Chart helper functions
# =========================================

def display_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_image(path):

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info("Visualization unavailable.")


def add_failure_regions(fig, start, end):

    for event in failure_events.itertuples():

        if event.end >= start and event.start <= end:

            fig.add_vrect(
                x0=max(event.start, start),
                x1=min(event.end, end),
                fillcolor="red",
                opacity=0.15,
                line_width=0
            )

    return fig


def model_comparison(data, metric):

    ordered = data.sort_values(
        metric, ascending=True
    )

    fig = px.bar(
        ordered,
        x=metric,
        y="Model",
        orientation="h",
        color=metric,
        color_continuous_scale="Teal",
        text_auto=".4f"
    )

    fig.update_layout(
        coloraxis_showscale=False,
        height=500
    )

    return fig


# =========================================
# 5. Executive overview
# =========================================

if page == "Executive Overview":

    st.title("Industrial AI Monitoring Platform")

    st.caption(
        "Predictive maintenance, fault detection, "
        "anomaly detection and model monitoring"
    )

    best = fault_results.loc[
        fault_results["F1"].idxmax()
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Sensor observations", "1.52M")
    col2.metric("Original sensors", "15")
    col3.metric("Engineered features", "168")
    col4.metric("Documented failures", "4")

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Best test F1",
        f"{best['F1']:.4f}"
    )

    col2.metric(
        "Best F1 model recall",
        f"{best['Recall']:.2%}"
    )

    col3.metric(
        "High-drift sensors",
        monitoring["High_Drift_Features"]
    )

    col4.metric(
        "Monitoring status",
        "Drift Warning"
        if monitoring["High_Drift_Features"] > 0
        else "Stable"
    )

    st.warning(
        "Strong validation performance did not "
        "generalize reliably to the held-out failure. "
        "Models require further validation before "
        "industrial deployment."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Fault detection performance")

        display_chart(
            model_comparison(fault_results, "F1")
        )

    with right:

        st.subheader("Sensor drift severity")

        test_drift = drift_results[
            drift_results["Period"] == "Test"
        ].sort_values("PSI")

        fig = px.bar(
            test_drift,
            x="PSI",
            y="Feature",
            orientation="h",
            color="Drift_Status",
            color_discrete_map={
                "High": "#ef4444",
                "Moderate": "#f59e0b",
                "Low": "#22c55e"
            }
        )

        fig.add_vline(
            x=0.25,
            line_dash="dash",
            line_color="red"
        )

        display_chart(fig)

    st.subheader("Documented failure events")

    fig = px.timeline(
        failure_events,
        x_start="start",
        x_end="end",
        y="event_id",
        color="failure_type"
    )

    display_chart(fig)

    st.dataframe(
        failure_events,
        use_container_width=True,
        hide_index=True
    )

# =========================================
# 6. Sensor monitoring
# =========================================

elif page == "Sensor Monitoring":

    st.title("Equipment Sensor Monitoring")

    df = load_sensor_data()

    selected_features = st.multiselect(
        "Select sensors",
        features,
        default=[
            "DV_pressure",
            "Oil_temperature",
            "Motor_current"
        ]
    )

    selected_dates = st.date_input(
        "Monitoring period",
        value=(
            df["timestamp"].min().date(),
            df["timestamp"].max().date()
        ),
        min_value=df["timestamp"].min().date(),
        max_value=df["timestamp"].max().date()
    )

    if len(selected_dates) != 2:
        st.stop()

    start = pd.Timestamp(selected_dates[0])

    end = (
        pd.Timestamp(selected_dates[1])
        + pd.Timedelta(days=1)
    )

    period = df[
        (df["timestamp"] >= start)
        & (df["timestamp"] < end)
    ].copy()

    if period.empty:
        st.warning("No observations in this period.")
        st.stop()

    resolution = st.selectbox(
        "Chart resolution",
        ["1 minute", "5 minutes", "15 minutes", "1 hour"],
        index=1
    )

    frequency = {
        "1 minute": "1min",
        "5 minutes": "5min",
        "15 minutes": "15min",
        "1 hour": "1h"
    }[resolution]

    col1, col2, col3 = st.columns(3)

    col1.metric("Observations", f"{len(period):,}")

    col2.metric(
        "Reported failure readings",
        f"{int(period['is_failure'].sum()):,}"
    )

    col3.metric(
        "Failure reading percentage",
        f"{period['is_failure'].mean():.2%}"
    )

    for feature in selected_features:

        resampled = (
            period.set_index("timestamp")[feature]
            .resample(frequency)
            .mean()
            .reset_index()
        )

        fig = px.line(
            resampled,
            x="timestamp",
            y=feature,
            title=feature
        )

        add_failure_regions(fig, start, end)

        display_chart(fig)

    st.subheader("Descriptive statistics")

    if selected_features:

        st.dataframe(
            period[selected_features]
            .describe().round(4),
            use_container_width=True
        )

# =========================================
# 7. Fault detection
# =========================================

elif page == "Fault Detection":

    st.title("Supervised Fault Detection")

    metric = st.selectbox(
        "Comparison metric",
        [
            "F1",
            "Average_Precision",
            "ROC_AUC",
            "Precision",
            "Recall",
            "Accuracy"
        ]
    )

    display_chart(
        model_comparison(fault_results, metric)
    )

    st.subheader("Held-out test results")

    st.dataframe(
        fault_results.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Validation vs. test performance")

    comparison = performance_drift.melt(
        id_vars="Model",
        value_vars=["Validation_AP", "Test_AP"],
        var_name="Dataset",
        value_name="Average Precision"
    )

    fig = px.bar(
        comparison,
        x="Model",
        y="Average Precision",
        color="Dataset",
        barmode="group"
    )

    display_chart(fig)

    show_image(
        RESULTS / "final_evaluation/"
        "fault_precision_recall.png"
    )

# =========================================
# 8. Predictive maintenance
# =========================================

elif page == "Predictive Maintenance":

    st.title("Advance Failure Prediction")

    st.warning(
        "None of the evaluated horizons demonstrated "
        "reliable advance warning performance on F4."
    )

    horizon_results = load_csv(
        RESULTS / "horizon_experiment/"
        "horizon_comparison.csv"
    )

    horizon_results["Model"] = (
        "Prediction_XGBoost_"
        + horizon_results["Horizon_hours"]
        .map(lambda h: f"{h:g}")
        + "h"
    )

    comparison = horizon_results[
        ["Model", "Horizon_hours", "AP_Lift"]
    ].merge(
        prediction_results[
            ["Model", "AP_Lift"]
        ],
        on="Model",
        suffixes=("_Validation", "_Test")
    )

    comparison = comparison.sort_values(
        "Horizon_hours"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison["Horizon_hours"].astype(str),
            y=comparison["AP_Lift_Validation"],
            name="Validation"
        )
    )

    fig.add_trace(
        go.Bar(
            x=comparison["Horizon_hours"].astype(str),
            y=comparison["AP_Lift_Test"],
            name="Test"
        )
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        annotation_text="No-skill baseline"
    )

    fig.update_layout(
        barmode="group",
        xaxis_title="Prediction horizon (hours)",
        yaxis_title="Average Precision Lift"
    )

    display_chart(fig)

    st.subheader("Test performance")

    st.dataframe(
        prediction_results.round(6),
        use_container_width=True,
        hide_index=True
    )

    show_image(
        RESULTS / "horizon_experiment/"
        "horizon_precision_recall.png"
    )

# =========================================
# 9. Alarm evaluation
# =========================================

elif page == "Alarm Evaluation":

    st.title("Operational Alarm Evaluation")

    task = st.selectbox(
        "Prediction task",
        [
            "Fault_Detection",
            "Predictive_Maintenance"
        ]
    )

    selected = event_results[
        event_results["Task"] == task
    ]

    fig = px.bar(
        selected.sort_values("False_Alarms_Per_Day"),
        x="False_Alarms_Per_Day",
        y="Model",
        orientation="h",
        color="Events_Detected",
        text_auto=".2f"
    )

    display_chart(fig)

    model = st.selectbox(
        "Inspect model",
        selected["Model"].tolist()
    )

    result = selected[
        selected["Model"] == model
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Events detected",
        f"{int(result['Events_Detected'])}/"
        f"{int(result['Total_Events'])}"
    )

    col2.metric(
        "False alarms per monitored day",
        f"{result['False_Alarms_Per_Day']:.2f}"
    )

    col3.metric(
        "Alarm readings",
        f"{result['Alarm_Reading_Percentage']:.2f}%"
    )

    show_image(
        RESULTS / "event_evaluation/"
        f"{model}_F4.png"
    )

    st.dataframe(
        individual_events[
            individual_events["Model"] == model
        ],
        use_container_width=True,
        hide_index=True
    )

# =========================================
# 10. Anomaly detection
# =========================================

elif page == "Anomaly Detection":

    st.title("Unsupervised Anomaly Detection")

    tab1, tab2, tab3 = st.tabs([
        "Operating Regimes",
        "Isolation Forest",
        "Deep Autoencoder"
    ])

    with tab1:

        st.subheader("PCA and K-Means")

        col1, col2 = st.columns(2)

        col1.metric("Operating regimes", "2")
        col2.metric("PCA components at 95%", "8")

        show_image(
            RESULTS / "unsupervised/pca_clusters.png"
        )

        show_image(
            RESULTS / "unsupervised/"
            "pca_explained_variance.png"
        )

        profiles = load_csv(
            RESULTS / "unsupervised/"
            "cluster_profiles.csv"
        )

        st.dataframe(
            profiles.round(4),
            use_container_width=True
        )

    with tab2:

        show_image(
            RESULTS / "unsupervised/"
            "anomaly_score_distribution.png"
        )

        show_image(
            RESULTS / "unsupervised/"
            "isolation_forest_pr.png"
        )

    with tab3:

        col1, col2 = st.columns(2)

        with col1:

            show_image(
                RESULTS / "autoencoder/"
                "learning_curves.png"
            )

        with col2:

            show_image(
                RESULTS / "autoencoder/"
                "anomaly_distribution.png"
            )

        show_image(
            RESULTS / "autoencoder/"
            "sensor_error_contributions.png"
        )

# =========================================
# 11. Explainable AI
# =========================================

elif page == "Explainable AI":

    st.title("Model Explainability")

    model = st.selectbox(
        "Select model",
        [
            "Fault_XGBoost",
            "Fault_Weighted_XGBoost",
            "LSTM"
        ]
    )

    if model == "LSTM":

        st.warning(
            "Integrated Gradients failed numerical "
            "convergence checks. These visualizations "
            "are exploratory and should not be treated "
            "as reliable quantitative explanations."
        )

        show_image(
            RESULTS / "lstm_explainability/"
            "sensor_importance.png"
        )

        show_image(
            RESULTS / "lstm_explainability/"
            "global_temporal_heatmap.png"
        )

    else:

        importance = load_csv(
            RESULTS / "explainable_ai/"
            f"{model}_shap_importance.csv"
        ).head(15)

        fig = px.bar(
            importance.iloc[::-1],
            x="Mean_Absolute_SHAP",
            y="Feature",
            orientation="h",
            color="Mean_Absolute_SHAP",
            color_continuous_scale="Teal"
        )

        display_chart(fig)

        show_image(
            RESULTS / "explainable_ai/"
            f"{model}_shap_beeswarm.png"
        )

        category = st.selectbox(
            "Individual prediction explanation",
            [
                "True_Positive",
                "True_Negative",
                "False_Positive",
                "False_Negative"
            ]
        )

        show_image(
            RESULTS / "explainable_ai/"
            f"{model}_{category}_waterfall.png"
        )

        st.caption(
            "SHAP explains model outputs, "
            "not physical causality."
        )

# =========================================
# 12. Drift monitoring
# =========================================

elif page == "Drift Monitoring":

    st.title("Data and Model Drift Monitoring")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "High drift",
        monitoring["High_Drift_Features"]
    )

    col2.metric(
        "Moderate drift",
        monitoring["Moderate_Drift_Features"]
    )

    col3.metric(
        "Low drift",
        monitoring["Low_Drift_Features"]
    )

    period = st.radio(
        "Comparison period",
        ["Validation", "Test"],
        horizontal=True,
        index=1
    )

    selected = drift_results[
        drift_results["Period"] == period
    ].sort_values("PSI")

    fig = px.bar(
        selected,
        x="PSI",
        y="Feature",
        orientation="h",
        color="Drift_Status",
        color_discrete_map={
            "High": "#ef4444",
            "Moderate": "#f59e0b",
            "Low": "#22c55e"
        }
    )

    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color="orange"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="red"
    )

    display_chart(fig)

    st.subheader("Monthly distribution drift")

    show_image(
        RESULTS / "drift_monitoring/"
        "monthly_drift_heatmap.png"
    )

    st.subheader("Model performance deterioration")

    show_image(
        RESULTS / "drift_monitoring/"
        "AP_performance_drift.png"
    )

    show_image(
        RESULTS / "drift_monitoring/"
        "F1_performance_drift.png"
    )

    st.dataframe(
        selected.round(6),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "PSI thresholds are heuristic. "
        "Distribution drift alone does not establish "
        "the cause of model performance changes."
    )

# =========================================
# 13. Historical test-data replay
# =========================================

elif page == "Historical Replay":

    st.title("Historical Equipment Replay")

    st.caption(
        "Replay saved test predictions. "
        "This is not a live equipment connection."
    )

    model = st.selectbox(
        "Monitoring model",
        fault_results["Model"].tolist()
    )

    predictions = load_parquet(
        RESULTS / "final_evaluation/"
        f"{model}_predictions.parquet"
    ).sort_values("timestamp")

    threshold = float(
        fault_results.loc[
            fault_results["Model"] == model,
            "Threshold"
        ].iloc[0]
    )

    replay_start = pd.Timestamp(
        "2020-07-15 02:30:00"
    )

    replay_end = pd.Timestamp(
        "2020-07-16 07:00:00"
    )

    window = predictions[
        (predictions["timestamp"] >= replay_start)
        &
        (predictions["timestamp"] <= replay_end)
    ].reset_index(drop=True)

    if window.empty:
        st.warning("Replay observations unavailable.")
        st.stop()

    position = st.slider(
        "Replay position",
        min_value=0,
        max_value=len(window) - 1,
        value=0
    )

    current = window.iloc[position]

    visible = window.iloc[:position + 1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Timestamp",
        current["timestamp"].strftime("%H:%M:%S")
    )

    col2.metric(
        "Model score",
        f"{current['Score']:.6f}"
    )

    col3.metric(
        "Threshold",
        f"{threshold:.6f}"
    )

    if current["Prediction"] == 1:
        st.error("MODEL ALARM")
    else:
        st.info("NO MODEL ALARM")

    if current["Actual"] == 1:
        st.warning("Reported failure active")

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=visible["timestamp"],
            y=visible["Score"],
            name="Model score",
            mode="lines"
        )
    )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="orange",
        annotation_text="Alarm threshold"
    )

    add_failure_regions(
        fig,
        replay_start,
        current["timestamp"]
    )

    fig.update_xaxes(
        range=[replay_start, replay_end]
    )

    display_chart(fig)

    st.subheader("Sensor readings during replay")

    raw = load_sensor_data()

    sensor = st.selectbox(
        "Replay sensor",
        features
    )

    sensor_window = raw[
        (raw["timestamp"] >= replay_start)
        &
        (
            raw["timestamp"]
            <= current["timestamp"]
        )
    ]

    fig = px.line(
        sensor_window,
        x="timestamp",
        y=sensor
    )

    fig.update_xaxes(
        range=[replay_start, replay_end]
    )

    add_failure_regions(
        fig,
        replay_start,
        current["timestamp"]
    )

    display_chart(fig)

# =========================================
# 14. Project information
# =========================================

elif page == "Project Information":

    st.title("About This Project")

    st.markdown("""
    ## Industrial AI Predictive Maintenance

    **Developer:** Michael Khalafian

    **Dataset:** UCI MetroPT-3 Air Compressor

    ### Technologies

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - PyTorch and CUDA
    - SHAP and Captum
    - Streamlit and Plotly

    ### Implemented methods

    - Exploratory and statistical analysis
    - Temporal feature engineering
    - Logistic Regression and Random Forest
    - GPU-accelerated XGBoost
    - PCA and K-Means clustering
    - Isolation Forest
    - Multilayer Perceptron
    - Deep Autoencoder
    - LSTM recurrent neural network
    - Explainable AI
    - Event-level alarm evaluation
    - Data drift monitoring

    ### Limitations

    - Only four documented independent failure events.
    - Two training events, one validation event
      and one held-out test event.
    - Severe class imbalance.
    - Substantial temporal distribution drift.
    - Poor generalization to the held-out failure.
    - Unreported failures may exist in presumed
      normal observations.
    - LSTM attribution convergence was insufficient.
    - Historical research prototype, not a
      production-ready industrial safety system.
    """)

    st.link_button(
        "View original dataset",
        "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset"
    )

# =========================================
# 15. Footer
# =========================================

st.divider()

st.caption(
    "Industrial AI Predictive Maintenance | "
    "Michael Khalafian | Research Portfolio Project"
)
