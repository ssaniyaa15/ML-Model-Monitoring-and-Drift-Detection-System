# ML Model Monitoring & Drift Detection System

A production-style machine learning monitoring system designed to detect statistical data drift, multivariate joint distribution shifts, and model performance decay in deployed models. 

This project uses the Kaggle **"Give Me Some Credit"** credit risk dataset to train a baseline Random Forest classifier and simulates 5 distinct incoming batches of production data (incorporating various types of feature shifts, correlation reversals, and label noise) to validate drift detection pipelines.

---

## Architecture Overview

Below is the end-to-end data flow of the monitoring and alerting system:

```
+---------------------+
| Reference Data      |
| (Training Baseline) |
+----------+----------+
           |
           v
+---------------------+
| Preprocessing/      |
| Imputation          |
+----------+----------+
           |
           v
+---------------------+
| Baseline Classifier |
| (Random Forest)     |
+----------+----------+
           |
           | (Saves Model, Imputer & Metrics)
           v
+-------------------------------------------------------------------------------+
|                             MONITORING PIPELINE                               |
|                                                                               |
|   +-----------------------+  +-----------------------+  +------------------+  |
|   |   Univariate Check    |  |  Multivariate Check   |  | Performance Check|  |
|   |    (KS-test & PSI)    |  |  (Domain Classifier)  |  |  (F1 Decay vs    |  |
|   |                       |  |                       |  |  Proxy KS Shift) |  |
|   +-----------+-----------+  +-----------+-----------+  +--------+---------+  |
|               |                          |                       |            |
+---------------|--------------------------|-----------------------|------------+
                |                          |                       |
                +--------------------------+-----------------------+
                                           |
                                           v
                             +---------------------------+
                             |       Alert Engine        |
                             |   (Evaluates Thresholds)  |
                             +-------------+-------------+
                                           |
                                           v
                             +---------------------------+
                             |      Dashboard App        |
                             | (Streamlit Visualization) |
                             +---------------------------+
```

---

## Why This Approach? (Key Differentiators)

### 1. Dual-Condition Alerting for Univariate Features
A naive monitoring setup might alert on *any* univariate shift where a statistical test (like the Kolmogorov-Smirnov test) has a p-value < 0.05. However, on large datasets, statistical tests have immense power and will flag tiny, clinically/economically irrelevant shifts as statistically significant, leading to alert fatigue.
* **Our Solution**: We require **both** conditions to be met for a feature-level alert:
  $$\text{drift\_flag} = (\text{KS p-value} < 0.05) \land (\text{PSI} > 0.25)$$
* **Why**: The KS test validates that a shift exists with high confidence, while the Population Stability Index (PSI) quantifies the actual magnitude of the shift. Requiring both reduces false positive alerts due to sample size noise.

### 2. Multivariate Domain Classifier Drift Detection
Univariate checks examine features in isolation. They fail to detect shifts where individual feature ranges remain unchanged but their joint distributions or correlations shift.
* **Our Solution**: We train a binary **Domain Classifier** (Random Forest) using cross-validation to distinguish between reference data (label `0`) and incoming batch data (label `1`).
* **Why**:
  - If the classifier can easily distinguish the samples (Mean CV AUC-ROC > 0.75), a multivariate distribution shift has occurred.
  - This method catches complex correlation flips (e.g., if age and income correlations invert).
  - Feature importances extracted from the domain classifier indicate exactly *which* features contributed most to the dataset separation, guiding debugging.

---

## Simulated Batches & Results

To validate the monitoring pipelines, the training dataset was split (70% reference, 30% pool), and 5 distinct batches of 2,000 samples each were simulated with artificial modifications:

1. **Batch 1 (Stable / No Drift)**: A random, unmodified slice of the pool.
   * *Expected*: No univariate flags, Domain AUC ~ 0.50, performance stable.
2. **Batch 2 (Univariate Shift - Income)**: `MonthlyIncome` shifted downwards by 50%.
   * *Expected*: `MonthlyIncome` flagged, Domain AUC > 0.75.
3. **Batch 3 (Univariate Shift - Utilization)**: `RevolvingUtilizationOfUnsecuredLines` scaled up by 3.0.
   * *Expected*: `RevolvingUtilizationOfUnsecuredLines` flagged, Domain AUC > 0.75.
4. **Batch 4 (Multivariate Correlation Drift)**: Reversion of the correlation between `age` and `MonthlyIncome` (younger users assigned high income, older users assigned low income).
   * *Expected*: No univariate flags (individual distributions match reference), but **Domain Classifier AUC > 0.75**, identifying `age` and `MonthlyIncome` as the primary drivers of shift.
5. **Batch 5 (Model Performance Decay)**: Artificial label noise injected (40% of target flipped) and primary features corrupted.
   * *Expected*: Standard F1-score falls below baseline F1 by > 5%, triggering a `RETRAIN_RECOMMENDED` alert.

---

## Setup & Running the System

### 1. Installation
Install the required packages in your Python environment:
```bash
pip install -r requirements.txt
```

### 2. Data Download & Model Setup
Generate the directories and download/simulate the credit dataset:
```bash
python -m scripts.prepare_data
```
Train the baseline Random Forest classifier on the reference data:
```bash
python -m src.baseline_model
```

### 3. Run the Dashboard
Launch the interactive Streamlit monitoring dashboard:
```bash
streamlit run dashboard/app.py
```

### 4. Run Unit Tests
Execute the pytest suite verifying the drift metrics and alert logic:
```bash
python -m pytest -v
```

---

## Future Improvements & Production Limitations

1. **Delayed Label Availability**: In credit scoring or fraud detection, ground-truth labels (whether a borrower defaulted within 2 years) can take years to materialize. Relying on active performance tracking (F1/Accuracy) in real-time is unrealistic. 
   * *Improvement*: Our system handles this by implementing a **Prediction Probability Proxy**. If labels are missing, it compares predicted delinquency probability distributions against training-time probability outputs via a KS-test.
2. **Pre-processing / Imputation Skew**: In production, feature imputation parameters must be fixed to the reference values to avoid data leakage or training-serving skew. Our pipeline successfully serializes the median imputer fit on reference data and applies it to incoming batches.
3. **Drift Remediation**: Re-training a model on drifted data can sometimes propagate bad patterns or noise. A production alerting system should trigger robust diagnostic workflows (e.g. data quality checks, covariate analysis) before committing to automatic retraining.
