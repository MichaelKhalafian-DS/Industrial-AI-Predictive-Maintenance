
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import time

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    silhouette_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve
)

# =========================================
# 1. Configuration
# =========================================

output = Path("results/unsupervised")
output.mkdir(parents=True, exist_ok=True)

model_output = Path("models/unsupervised")
model_output.mkdir(parents=True, exist_ok=True)

features = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature",
    "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level",
    "Caudal_impulses"
]

# =========================================
# 2. Load data
# =========================================

df = pd.read_parquet(
    "data/processed/metropt3_labeled.parquet",
    filters=[
        ("timestamp", "<", pd.Timestamp("2020-07-01"))
    ]
)

validation_start = pd.Timestamp("2020-06-02")
test_start = pd.Timestamp("2020-07-01")

train = df[
    df["timestamp"] <
    validation_start - pd.Timedelta(hours=6)
].copy()

validation = df[
    (df["timestamp"] >= validation_start)
    &
    (df["timestamp"] <
     test_start - pd.Timedelta(hours=6))
].copy()

# =========================================
# 3. Identify presumed normal training data
# =========================================

normal_mask = train["is_failure"].eq(0)

events = pd.read_csv(
    "results/labeling/failure_events.csv",
    parse_dates=["start", "end"]
)

for event in events.itertuples(index=False):

    if event.start >= validation_start:
        continue

    excluded = (
        (train["timestamp"] >=
         event.start - pd.Timedelta(hours=24))
        &
        (train["timestamp"] <= event.end)
    )

    normal_mask &= ~excluded

normal = train.loc[normal_mask].copy()

print("Normal training observations:", len(normal))
print("Validation observations:", len(validation))

# =========================================
# 4. Scale features
# =========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    normal[features]
).astype(np.float32)

X_val = scaler.transform(
    validation[features]
).astype(np.float32)

y_val = validation["is_failure"].to_numpy()

joblib.dump(
    scaler,
    model_output / "scaler.joblib"
)

# Reproducible training sample
rng = np.random.default_rng(42)

sample_indices = rng.choice(
    len(X_train),
    size=min(100000, len(X_train)),
    replace=False
)

X_sample = X_train[sample_indices]

# =========================================
# 5. Principal Component Analysis
# =========================================

print("\n--- PCA ANALYSIS ---")

pca = PCA()

pca.fit(X_sample)

variance = pca.explained_variance_ratio_
cumulative = np.cumsum(variance)

components_95 = int(
    np.searchsorted(cumulative, 0.95) + 1
)

print("Explained variance:", variance.round(4))
print("Components for 95% variance:", components_95)

joblib.dump(
    pca,
    model_output / "pca.joblib"
)

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative) + 1),
    cumulative,
    marker="o"
)

plt.axhline(
    0.95,
    color="red",
    linestyle="--",
    label="95% variance"
)

plt.xlabel("Number of principal components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA Explained Variance")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "pca_explained_variance.png",
    dpi=300
)

plt.close()

# =========================================
# 6. Find suitable number of clusters
# =========================================

print("\n--- K-MEANS CLUSTER SELECTION ---")

cluster_results = []

best_score = -1
best_model = None
best_k = None

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_sample)

    score = silhouette_score(
        X_sample,
        labels,
        sample_size=5000,
        random_state=42
    )

    cluster_results.append({
        "Clusters": k,
        "Inertia": model.inertia_,
        "Silhouette": score
    })

    print(
        f"K={k} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Silhouette={score:.4f}"
    )

    if score > best_score:

        best_score = score
        best_model = model
        best_k = k

print("\nSelected clusters:", best_k)
print("Best silhouette score:", best_score)

cluster_df = pd.DataFrame(cluster_results)

cluster_df.to_csv(
    output / "cluster_selection.csv",
    index=False
)

joblib.dump(
    best_model,
    model_output / "kmeans.joblib"
)

# =========================================
# 7. Elbow and silhouette plots
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5)
)

axes[0].plot(
    cluster_df["Clusters"],
    cluster_df["Inertia"],
    marker="o"
)

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters")
axes[0].set_ylabel("Inertia")

axes[1].plot(
    cluster_df["Clusters"],
    cluster_df["Silhouette"],
    marker="o"
)

axes[1].set_title("Silhouette Analysis")
axes[1].set_xlabel("Number of clusters")
axes[1].set_ylabel("Silhouette score")

plt.tight_layout()

plt.savefig(
    output / "cluster_selection.png",
    dpi=300
)

plt.close()

# =========================================
# 8. Visualize operating regimes
# =========================================

cluster_labels = best_model.predict(X_sample)

pca_coordinates = pca.transform(
    X_sample
)[:, :2]

plot_data = pd.DataFrame({
    "PC1": pca_coordinates[:, 0],
    "PC2": pca_coordinates[:, 1],
    "Cluster": cluster_labels.astype(str)
})

plot_data = plot_data.sample(
    min(20000, len(plot_data)),
    random_state=42
)

plt.figure(figsize=(12, 8))

sns.scatterplot(
    data=plot_data,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="tab10",
    s=8,
    alpha=0.5
)

plt.title("Industrial Equipment Operating Regimes")
plt.tight_layout()

plt.savefig(
    output / "pca_clusters.png",
    dpi=300
)

plt.close()

# =========================================
# 9. Analyze cluster characteristics
# =========================================

normal["cluster"] = best_model.predict(X_train)

profiles = normal.groupby("cluster")[
    features
].mean()

profiles["Observations"] = (
    normal.groupby("cluster").size()
)

print("\n--- CLUSTER PROFILES ---")
print(profiles.round(3).to_string())

profiles.to_csv(
    output / "cluster_profiles.csv"
)

# =========================================
# 10. Train Isolation Forest
# =========================================

print("\n--- ISOLATION FOREST ---")

isolation = IsolationForest(
    n_estimators=200,
    max_samples=1024,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

start = time.perf_counter()

isolation.fit(X_sample)

training_time = time.perf_counter() - start

# Higher score means more anomalous
scores = -isolation.score_samples(X_val)

ap = average_precision_score(y_val, scores)
auc = roc_auc_score(y_val, scores)

# =========================================
# 11. Select validation threshold
# =========================================

precision, recall, thresholds = (
    precision_recall_curve(y_val, scores)
)

denominator = precision[:-1] + recall[:-1]

f1_values = np.divide(
    2 * precision[:-1] * recall[:-1],
    denominator,
    out=np.zeros_like(denominator),
    where=denominator > 0
)

best_index = np.argmax(f1_values)

threshold = float(thresholds[best_index])

predictions = (
    scores >= threshold
).astype(int)

result = {
    "Model": "Isolation_Forest",
    "Average_Precision": ap,
    "Baseline_AP": float(y_val.mean()),
    "AP_Lift": ap / y_val.mean(),
    "ROC_AUC": auc,
    "Precision": precision_score(
        y_val, predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_val, predictions, zero_division=0
    ),
    "F1": f1_score(
        y_val, predictions, zero_division=0
    ),
    "Threshold": threshold,
    "Training_Time_Seconds": training_time
}

print("\n--- ANOMALY DETECTION RESULTS ---")

for key, value in result.items():
    print(key, ":", value)

pd.DataFrame([result]).to_csv(
    output / "isolation_forest_results.csv",
    index=False
)

# =========================================
# 12. Save model and metadata
# =========================================

joblib.dump(
    isolation,
    model_output / "isolation_forest.joblib"
)

metadata = {
    "features": features,
    "threshold": threshold,
    "selected_clusters": best_k,
    "target": "is_failure"
}

with open(
    model_output / "metadata.json", "w"
) as file:

    json.dump(metadata, file, indent=4)

# =========================================
# 13. Anomaly score visualization
# =========================================

validation["anomaly_score"] = scores

plt.figure(figsize=(12, 6))

sns.histplot(
    data=validation,
    x="anomaly_score",
    hue="is_failure",
    bins=80,
    stat="density",
    common_norm=False,
    element="step",
    alpha=0.4
)

plt.axvline(
    threshold,
    color="red",
    linestyle="--",
    label="Selected threshold"
)

plt.title("Anomaly Scores by Failure Status")
plt.xlabel("Isolation Forest anomaly score")
plt.tight_layout()

plt.savefig(
    output / "anomaly_score_distribution.png",
    dpi=300
)

plt.close()

# =========================================
# 14. Precision-recall curve
# =========================================

plt.figure(figsize=(10, 6))

plt.plot(
    recall,
    precision,
    label=f"Isolation Forest AP={ap:.4f}"
)

plt.axhline(
    y_val.mean(),
    color="gray",
    linestyle="--",
    label="No-skill baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Unsupervised Anomaly Detection")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "isolation_forest_pr.png",
    dpi=300
)

plt.close()

print("\nUnsupervised learning completed!")
print("Results saved to:", output.resolve())
