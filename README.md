# ML Model Monitoring & Drift Detection System

A  machine learning monitoring system designed to detect statistical data drift, multivariate joint distribution shifts, and model performance decay in deployed models. 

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

