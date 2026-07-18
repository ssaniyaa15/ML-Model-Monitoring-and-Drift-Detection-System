import json
import joblib
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, Any, Optional, Tuple

from src import config

def load_baseline_artifacts() -> Tuple[Any, Any, Dict[str, float]]:
    """
    Loads saved baseline model, imputer, and metrics from the models directory.
    
    Returns:
        Tuple containing:
          - Trained model object
          - Fitted SimpleImputer object
          - Dictionary of baseline metrics
    """
    if not config.MODEL_PATH.exists() or not config.IMPUTER_PATH.exists():
        raise FileNotFoundError(
            "Baseline artifacts are missing. Run baseline_model.py first to train the model."
        )
        
    model = joblib.load(config.MODEL_PATH)
    imputer = joblib.load(config.IMPUTER_PATH)
    
    with open(config.BASELINE_METRICS_PATH, "r") as f:
        baseline_metrics = json.load(f)
        
    return model, imputer, baseline_metrics

def monitor_performance(
    current_df: pd.DataFrame, 
    reference_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Monitors model performance on the incoming batch.
    
    If true labels are present in current_df:
        Computes Accuracy, Precision, Recall, F1 and checks for F1 degradation.
    If true labels are missing (production latency):
        Flags that metrics are unavailable and computes a proxy metric:
        the shift in prediction probability distribution (via KS-test) against reference data.
        
    Args:
        current_df: The incoming batch dataframe.
        reference_df: Optional reference dataframe, used for the prediction proxy check if labels are missing.
        
    Returns:
        A dictionary containing performance metrics, flags, and warnings.
    """
    model, imputer, baseline_metrics = load_baseline_artifacts()
    
    # Preprocess current features
    X_curr = current_df[config.MONITORED_FEATURES].copy()
    X_curr_imputed = pd.DataFrame(imputer.transform(X_curr), columns=config.MONITORED_FEATURES)
    
    # Generate predictions and probabilities
    preds = model.predict(X_curr_imputed)
    probs = model.predict_proba(X_curr_imputed)[:, 1]
    
    results = {
        "labels_available": False,
        "performance_degradation": False,
        "metrics": {},
        "baseline_metrics": baseline_metrics,
        "proxy_drift_detected": False,
        "message": ""
    }
    
    # Check if target column (labels) is available in current batch
    if config.TARGET_COLUMN in current_df.columns:
        y_curr = current_df[config.TARGET_COLUMN].copy()
        
        # Calculate performance metrics
        acc = float(accuracy_score(y_curr, preds))
        prec = float(precision_score(y_curr, preds, zero_division=0))
        rec = float(recall_score(y_curr, preds, zero_division=0))
        f1 = float(f1_score(y_curr, preds, zero_division=0))
        
        results["labels_available"] = True
        results["metrics"] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        }
        
        # Check F1 degradation
        f1_drop = baseline_metrics["f1"] - f1
        if f1_drop > config.PERFORMANCE_F1_DROP_THRESHOLD:
            results["performance_degradation"] = True
            results["message"] = f"F1-score degraded by {f1_drop:.2%} (F1: {f1:.4f} vs Baseline: {baseline_metrics['f1']:.4f})"
        else:
            results["message"] = f"Performance is stable. F1: {f1:.4f} (Baseline: {baseline_metrics['f1']:.4f})"
            
    else:
        results["labels_available"] = False
        results["message"] = "Ground truth labels are missing. Performance metrics cannot be calculated."
        
        # Calculate Prediction Probability Proxy Shift if reference data is provided
        if reference_df is not None:
            # Get predictions on reference data for comparison
            X_ref = reference_df[config.MONITORED_FEATURES].copy()
            X_ref_imputed = pd.DataFrame(imputer.transform(X_ref), columns=config.MONITORED_FEATURES)
            ref_probs = model.predict_proba(X_ref_imputed)[:, 1]
            
            # Run KS test comparing predicted probability distribution
            ks_stat, ks_pvalue = ks_2samp(ref_probs, probs)
            
            results["metrics"] = {
                "prediction_mean_ref": float(np.mean(ref_probs)),
                "prediction_mean_curr": float(np.mean(probs)),
                "prediction_shift_ks_stat": ks_stat,
                "prediction_shift_pvalue": ks_pvalue
            }
            
            # If the p-value is extremely low, the prediction probability distributions differ significantly,
            # indicating the model is outputting risk profiles different from training time.
            if ks_pvalue < config.KS_PVALUE_THRESHOLD:
                results["proxy_drift_detected"] = True
                results["message"] += f" WARNING: Significant shift detected in prediction probability distributions (KS p-val: {ks_pvalue:.4e})."
        else:
            results["message"] += " Proxy analysis skipped because reference data was not provided."
            
    return results
