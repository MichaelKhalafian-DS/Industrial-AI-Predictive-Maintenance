
# Industrial AI — Predictive Maintenance & Fault Detection

An end-to-end industrial machine learning research platform
for railway air compressor monitoring, combining statistical
analysis, supervised learning, unsupervised learning,
deep learning, explainable AI, and model drift monitoring.

**Author:** Michael Khalafian

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine_Learning-green)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Status](https://img.shields.io/badge/Status-Research_Prototype-yellow)

## Dashboard Preview

![Executive Overview](screenshots/executive_overview.png)

## 1. Project Overview

This project investigates whether machine learning and deep
learning can identify equipment failures and early warning
signals using multivariate industrial sensor data.

The system addresses three primary objectives:

- Detect ongoing equipment failures.
- Predict failures before their reported occurrence.
- Monitor model reliability under changing operating conditions.

Unlike projects focused exclusively on validation accuracy,
this project examines model generalization, operational false
alarms, temporal distribution drift, and deployment limitations.

## 2. Dataset

The project uses the MetroPT-3 dataset from the UCI Machine
Learning Repository, containing historical measurements from
a railway air compressor.

| Property | Value |
|---|---:|
| Sensor observations | 1,516,948 |
| Original sensor variables | 15 |
| Engineered input features | 168 |
| Continuous sensors | 7 |
| Discrete sensors | 8 |
| Documented failure events | 4 |
| Temporal segments | 332 |
| Median sampling interval | 10 seconds |
| Observation period | February–September 2020 |

Dataset source:
https://doi.org/10.24432/C5VW3R

## 3. System Architecture

```mermaid
flowchart TD
    A[Raw Industrial Sensor Data] --> B[Data Cleaning]
    B --> C[Statistical Analysis]
    B --> D[Temporal Segmentation]
    D --> E[Failure Labeling]
    E --> F[Feature Engineering]
    F --> G[Chronological Data Splitting]
    G --> H[Supervised Machine Learning]
    G --> I[Unsupervised Learning]
    G --> J[Deep Learning]
    H --> K[Validation and Threshold Selection]
    I --> K
    J --> K
    K --> L[Held-Out Test Evaluation]
    L --> M[Event-Level Alarm Evaluation]
    L --> N[Explainable AI]
    L --> O[Drift Monitoring]
    M --> P[Streamlit Dashboard]
    N --> P
    O --> P
```

## 4. Data Engineering

The preprocessing pipeline includes:

- Timestamp parsing and chronological sorting.
- Missing-value and duplicate analysis.
- Sensor data type optimization.
- Parquet-based data storage.
- Temporal segmentation based on sampling gaps.
- Failure labeling using documented maintenance reports.
- Exclusion of incomplete feature histories.

### Feature Engineering

A total of 168 input features were constructed using:

- Original sensor measurements.
- Rolling averages and standard deviations.
- Rolling minimum and maximum values.
- Historical lag features.
- Sensor rate-of-change calculations.
- Pressure differentials.
- Binary operating-state proportions.
- Equipment switching frequencies.
- Sampling interval measurements.

Features were calculated causally within continuous temporal
segments to avoid using future measurements.

## 5. Experimental Design

The dataset was divided chronologically rather than randomly.

| Dataset | Documented Events | Purpose |
|---|---|---|
| Training | F1, F2 | Model fitting |
| Validation | F3 | Model selection and threshold optimization |
| Test | F4 | Held-out performance evaluation |

A six-hour purge interval was introduced before validation
and test boundaries.

Scaling parameters were fitted using training data only.
Prediction thresholds remained frozen during final testing.

The test period was excluded from model fitting and threshold
optimization, although the full dataset was inspected during
initial exploratory analysis.

## 6. Machine Learning Models

### Supervised Learning

- Dummy Classifier
- Logistic Regression
- Class-weighted Logistic Regression
- Random Forest
- XGBoost
- Class-weighted XGBoost

### Unsupervised Learning

- Principal Component Analysis (PCA)
- K-Means Clustering
- Isolation Forest

### Deep Learning

- Multilayer Perceptron (MLP)
- Class-weighted MLP
- Deep Autoencoder
- Long Short-Term Memory Network (LSTM)

Neural networks were implemented using PyTorch and trained
with GPU acceleration where applicable.

### LSTM Architecture

```mermaid
flowchart LR
    A[60 x 15 Sensor Sequence] --> B[LSTM Layer 1 - 64 Units]
    B --> C[LSTM Layer 2 - 64 Units]
    C --> D[Dense Layer - 32 Units]
    D --> E[ReLU and Dropout]
    E --> F[Output Logit]
    F --> G[Sigmoid Score]
    G --> H[Fault Classification]
```

The LSTM contains 56,129 trainable parameters and processes
60 consecutive observations per input sequence.

## 7. Held-Out Fault Detection Results

All fault detection models were evaluated using a common
set of 437,426 test observations, including 1,562 readings
associated with the reported failure.

| Model | Precision | Recall | F1 | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Weighted XGBoost | 0.0644 | 0.6268 | 0.1169 | 0.0854 | 0.9705 |
| Isolation Forest | 0.0361 | 0.6447 | 0.0684 | 0.0523 | 0.9555 |
| Autoencoder - Normal Threshold | 0.0266 | 0.1620 | 0.0457 | 0.0482 | 0.9641 |
| Autoencoder - Optimized | 0.0104 | 1.0000 | 0.0205 | 0.0482 | 0.9641 |
| LSTM | 0.0000 | 0.0000 | 0.0000 | 0.1008 | 0.7013 |
| Standard XGBoost | 0.0000 | 0.0000 | 0.0000 | 0.0036 | 0.4933 |
| Standard MLP | 0.0000 | 0.0000 | 0.0000 | 0.0027 | 0.3357 |
| Weighted MLP | 0.0000 | 0.0000 | 0.0000 | 0.0018 | 0.0768 |

![Fault Detection](screenshots/fault_detection.png)

### Key Findings

Weighted XGBoost achieved the highest test F1-score and
detected approximately 62.68% of reported failure readings.

The LSTM achieved the highest test average precision,
approximately 28 times the no-skill baseline. However, its
validation-selected classification threshold produced no
positive predictions during testing.

Despite achieving a validation F1-score of approximately
0.9875, the LSTM failed to detect the held-out event at its
frozen threshold.

These findings demonstrate why strong validation performance
alone is insufficient to establish industrial reliability.

## 8. Predictive Maintenance Experiments

Four advance failure prediction horizons were investigated.

| Prediction Horizon | Validation AP Lift | Test AP Lift | Test Recall |
|---|---:|---:|---:|
| 30 minutes | 14.98x | 0.89x | 0.00% |
| 1 hour | 3.95x | 0.97x | 0.00% |
| 3 hours | 1.32x | 1.06x | 0.00% |
| 6 hours | 0.95x | 0.55x | 84.81% |

The shorter prediction horizons demonstrated stronger
validation performance but did not generalize to the
held-out failure.

The six-hour model achieved high recall by generating alarms
on approximately 94.4% of test readings, making it
operationally impractical.

No evaluated prediction horizon demonstrated sufficiently
reliable advance failure prediction.

## 9. Event-Level Alarm Evaluation

Observation-level metrics were supplemented with operational
alarm analysis.

An alarm episode was defined as consecutive positive
predictions separated by no more than 60 seconds.

| Model | F4 Detected | Detection Delay | False Alarms/Day |
|---|---|---:|---:|
| Weighted XGBoost | Yes | 0 seconds | 21.08 |
| Isolation Forest | Yes | 20 seconds | 169.81 |
| Autoencoder - Optimized | Yes | 0 seconds | 96.77 |
| Autoencoder - Normal Threshold | Yes | 4.47 minutes | 51.35 |
| LSTM | No | N/A | 0.00 |

False alarms are defined relative to documented failure
windows. Undocumented anomalies may exist.

Weighted XGBoost detected the reported failure immediately,
but its false alarm burden remains substantial.

## 10. Explainable AI

### XGBoost Explainability

SHAP-based analysis was implemented to investigate model
decisions using:

- Global feature importance.
- SHAP beeswarm visualizations.
- Individual prediction waterfall plots.
- Feature dependence analysis.
- SHAP additivity verification.

DV_pressure rolling statistics emerged as influential
predictors of reported equipment failures.

### LSTM Explainability

Integrated Gradients was applied using Captum to investigate
sensor-level and temporal attribution.

Numerical convergence remained insufficient despite
increasing the integration resolution. Therefore, the LSTM
attributions are retained as exploratory experiments rather
than validated quantitative explanations.

![Explainable AI](screenshots/explainable_ai.png)

## 11. Data Drift and Model Monitoring

Distribution changes were evaluated using:

- Population Stability Index (PSI).
- Kolmogorov-Smirnov statistics.
- Wasserstein distance.
- Monthly sensor distribution comparisons.
- Validation-to-test performance comparisons.

### Most Significant Test Distribution Changes

| Sensor | PSI | Drift Severity |
|---|---:|---|
| DV_pressure | 1.9516 | High |
| Oil_temperature | 1.9113 | High |
| Oil_level | 1.0099 | High |
| TP2 | 0.4041 | High |
| Caudal_impulses | 0.3005 | High |
| Motor_current | 0.2163 | Moderate |

Five of the fifteen original sensor variables demonstrated
high distribution drift.

The most influential sensor, DV_pressure, also exhibited
the highest test PSI.

These findings identify a potential contributor to model
generalization problems but do not establish causality.
Changes in failure characteristics and class prevalence
may also affect performance.

![Drift Monitoring](screenshots/drift_monitoring.png)

## 12. Interactive Monitoring Dashboard

A ten-page Streamlit application was developed to integrate
the project's analytical and machine learning results.

Dashboard capabilities include:

- Executive monitoring overview.
- Interactive sensor visualization.
- Fault detection model comparisons.
- Predictive maintenance evaluation.
- Operational alarm analysis.
- Unsupervised anomaly detection.
- Explainable AI visualizations.
- Sensor distribution drift monitoring.
- Historical prediction replay.
- Project documentation.

### Sensor Monitoring

![Sensor Monitoring](screenshots/sensor_monitoring.png)

### Historical Equipment Replay

![Historical Replay](screenshots/historical_replay.png)

Historical replay uses saved model predictions and does not
represent a live connection to industrial equipment.

## 13. Repository Structure

```text
Industrial-AI-Predictive-Maintenance/
│
├── data/
│   └── processed/
├── models/
│   ├── baseline/
│   ├── advanced/
│   ├── horizons/
│   ├── fault_detection/
│   ├── unsupervised/
│   ├── mlp/
│   ├── autoencoder/
│   └── lstm/
├── results/
├── screenshots/
│
├── preprocessing.py
├── visualization.py
├── statistical_analysis.py
├── failure_labeling.py
├── feature_engineering.py
├── data_splitting.py
├── baseline_models.py
├── advanced_models.py
├── failure_analysis.py
├── horizon_experiment.py
├── fault_detection.py
├── unsupervised_learning.py
├── mlp_neural_network.py
├── deep_autoencoder.py
├── lstm_neural_network.py
├── explainable_ai.py
├── lstm_explainability.py
├── final_evaluation.py
├── event_evaluation.py
├── drift_monitoring.py
├── dashboard.py
├── requirements.txt
├── DATA_LICENSE.md
└── README.md
```

## 14. Installation

Python 3.13 is recommended.

```bash
git clone https://github.com/MichaelKhalafian-DS/Industrial-AI-Predictive-Maintenance.git

cd Industrial-AI-Predictive-Maintenance

python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### GPU Training

The original training environment used CUDA-enabled PyTorch
with CUDA 12.8.

For compatible NVIDIA GPUs:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

GPU-enabled training also requires compatible NVIDIA drivers.

### Launch the Dashboard

```bash
python -m streamlit run dashboard.py
```

Open:

http://localhost:8501

The dashboard uses included processed sensor data and saved
evaluation artifacts. Model retraining is not required.

## 15. Reproducing the Training Pipeline

Download the original MetroPT-3 dataset from UCI:

https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

Place the original CSV in:

```text
data/raw/MetroPT3(AirCompressor).csv
```

Execute the following scripts in sequence:

```bash
python preprocessing.py
python visualization.py
python statistical_analysis.py
python failure_labeling.py
python feature_engineering.py
python data_splitting.py
python baseline_models.py
python advanced_models.py
python failure_analysis.py
python horizon_experiment.py
python fault_detection.py
python unsupervised_learning.py
python mlp_neural_network.py
python deep_autoencoder.py
python lstm_neural_network.py
python explainable_ai.py
python lstm_explainability.py
python final_evaluation.py
python event_evaluation.py
python drift_monitoring.py
```

Raw and large intermediate datasets are excluded from Git
and must be downloaded or regenerated when reproducing the
full training pipeline.

## 16. Development Environment

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 7 7800X3D |
| GPU | NVIDIA RTX 5070 Ti |
| GPU Memory | 16 GB |
| System Memory | 32 GB |
| Operating System | Windows 11 |
| Python | 3.13 |
| CUDA Runtime | 12.8 |
| IDE | PyCharm |

## 17. Project Limitations

- Only four documented independent failure events.
- Limited diversity of training failures.
- Severe class imbalance.
- Significant temporal distribution drift.
- Poor generalization to the held-out failure.
- Potential undocumented failures in presumed normal data.
- High operational false alarm rates.
- Insufficient LSTM attribution convergence.
- No prospective or external equipment validation.
- No live industrial equipment integration.

This project is a research prototype and is not intended
for safety-critical or production industrial deployment.

## 18. Future Improvements

- Collect additional independent failure events.
- Validate models across multiple machines.
- Investigate operating-regime-specific anomaly detection.
- Explore temporal convolutional networks and Transformers.
- Develop adaptive monitoring and recalibration strategies.
- Evaluate alarm persistence and suppression policies.
- Investigate domain adaptation under distribution shift.
- Implement production-oriented inference APIs.
- Introduce automated model and data versioning.
- Perform prospective model validation.

## 19. Technical Skills Demonstrated

- Industrial time-series analysis
- Statistical analysis
- Data preprocessing and engineering
- Supervised and unsupervised machine learning
- Deep learning and neural network development
- GPU-accelerated model training
- Imbalanced classification
- Temporal validation
- Explainable artificial intelligence
- Model performance evaluation
- Distribution drift detection
- Interactive dashboard development
- Machine learning lifecycle management

## 20. Dataset Attribution

Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J.
MetroPT-3 Dataset. UCI Machine Learning Repository.

https://doi.org/10.24432/C5VW3R

The original dataset is licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0).

See DATA_LICENSE.md for additional information.

## Author

**Michael Khalafian**

Honours Bachelor of Data Science  
Seneca Polytechnic

GitHub: https://github.com/MichaelKhalafian-DS
