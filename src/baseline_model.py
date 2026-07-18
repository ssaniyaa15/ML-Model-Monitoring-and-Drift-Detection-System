import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, Any, Tuple

from src import config

def load_and_preprocess_reference_data(file_path: str) -> Tuple[pd.DataFrame, pd.Series, SimpleImputer]:
    """
    Loads reference data and fits a median imputer for handling missing values.
    
    Why median imputation? 
    MonthlyIncome and NumberOfDependents are highly skewed in credit risk datasets. 
    Imputing with the median prevents extreme outliers from distorting the baseline distribution.
    
    Args:
        file_path: Absolute path to reference CSV data.
        
    Returns:
        Tuple containing preprocessed features DataFrame, target Series, and the fitted SimpleImputer.
    """
    df = pd.read_csv(file_path)
    
    # Check that required columns exist
    for col in config.MONITORED_FEATURES + [config.TARGET_COLUMN]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' is missing from reference data.")
            
    X = df[config.MONITORED_FEATURES].copy()
    y = df[config.TARGET_COLUMN].copy()
    
    # Fit SimpleImputer on reference features
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=config.MONITORED_FEATURES)
    
    return X_imputed, y, imputer

def train_baseline_model(X: pd.DataFrame, y: pd.Series) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    """
    Trains a Random Forest classifier on reference features using a train-test split to record baseline metrics.
    
    Why Random Forest?
    It handles non-linear relationships, outlier credit ratios, and provides stable prediction probabilities 
    for credit delinquency forecasting.
    
    Args:
        X: Preprocessed reference feature dataframe.
        y: Reference targets.
        
    Returns:
        Tuple containing the trained RandomForestClassifier and a dictionary of baseline metrics.
    """
    # 80/20 train/test split to compute baseline metrics
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Balanced class weights to handle credit delinquency imbalance (~6.6% positives)
    clf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        random_state=42, 
        class_weight="balanced", 
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    
    # Evaluate baseline performance
    y_pred = clf.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0))
    }
    
    # Re-fit on full data for production deployment
    clf.fit(X, y)
    
    return clf, metrics

def save_artifacts(model: RandomForestClassifier, imputer: SimpleImputer, metrics: Dict[str, float]) -> None:
    """
    Saves the baseline artifacts (model, imputer, and metrics) to disk.
    
    Args:
        model: Trained classifier.
        imputer: Fitted median imputer.
        metrics: Dictionary of test performance metrics.
    """
    # Save model and imputer
    joblib.dump(model, config.MODEL_PATH)
    joblib.dump(imputer, config.IMPUTER_PATH)
    
    # Save baseline metrics
    with open(config.BASELINE_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Baseline model saved to {config.MODEL_PATH}")
    print(f"Imputer saved to {config.IMPUTER_PATH}")
    print(f"Baseline metrics saved to {config.BASELINE_METRICS_PATH}: {metrics}")

def main() -> None:
    """Main execution block to train the baseline model."""
    print("Starting baseline model training pipeline...")
    X_imputed, y, imputer = load_and_preprocess_reference_data(str(config.REFERENCE_DATA_PATH))
    model, metrics = train_baseline_model(X_imputed, y)
    save_artifacts(model, imputer, metrics)
    print("Baseline model training pipeline completed successfully!")

if __name__ == "__main__":
    main()
