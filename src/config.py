import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Data Paths
REFERENCE_DATA_PATH = DATA_DIR / "reference_data.csv"
CURRENT_BATCHES_DIR = DATA_DIR / "current_batches"

# Model Paths
MODEL_PATH = MODELS_DIR / "baseline_model.joblib"
IMPUTER_PATH = MODELS_DIR / "imputer.joblib"
BASELINE_METRICS_PATH = MODELS_DIR / "baseline_metrics.json"

# Logging Paths
ALERT_LOG_PATH = LOGS_DIR / "alert_history.csv"

# Model Target and Features
TARGET_COLUMN = "SeriousDlqin2yrs"

# Monitored features (10 numeric features from Give Me Some Credit dataset)
MONITORED_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents"
]

# Drift Thresholds
# Statistical significance threshold (KS Test p-value)
KS_PVALUE_THRESHOLD = 0.05

# Population Stability Index (PSI) Threshold:
# < 0.1: No significant change
# 0.1 - 0.25: Moderate change
# > 0.25: Significant change
PSI_THRESHOLD = 0.25

# Domain Classifier AUC ROC Threshold:
# > 0.75: Significant multivariate distribution shift
DOMAIN_AUC_THRESHOLD = 0.75

# Performance decay threshold: Retrain if F1-score drops by more than 5% (0.05)
PERFORMANCE_F1_DROP_THRESHOLD = 0.05
