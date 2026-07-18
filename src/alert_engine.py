import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple

from src import config

def evaluate_alerts(
    batch_id: str,
    univariate_results: List[Dict[str, Any]],
    domain_auc: float,
    performance_results: Dict[str, Any]
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Evaluates drift and performance results to determine if model retraining is recommended.
    
    Alert Conditions for RETRAIN_RECOMMENDED:
    1. Feature-level drift: Any feature has a drift_flag (PSI > 0.25 AND KS p-val < 0.05).
    2. Dataset-level drift: Domain classifier AUC-ROC exceeds DOMAIN_AUC_THRESHOLD (0.75).
    3. Performance-level degradation: F1-score drop exceeds PERFORMANCE_F1_DROP_THRESHOLD (5%).
    
    Args:
        batch_id: Name/Identifier of the batch checked.
        univariate_results: Output list of dicts from analyze_univariate_drift.
        domain_auc: Mean AUC-ROC from train_domain_classifier.
        performance_results: Output dict from monitor_performance.
        
    Returns:
        Tuple containing:
          - retrain_recommended (bool): Final decision on retraining.
          - reasons (List[str]): List of human-readable justifications.
          - alert_summary (Dict[str, Any]): Log details for the evaluation.
    """
    retrain_recommended = False
    reasons = []
    
    # 1. Check Univariate Feature-Level Drift
    flagged_features = [res["feature_name"] for res in univariate_results if res["drift_flag"]]
    if len(flagged_features) > 0:
        retrain_recommended = True
        reasons.append(
            f"Feature-level drift detected in {len(flagged_features)} features: {flagged_features} "
            f"(PSI > {config.PSI_THRESHOLD} and KS p-value < {config.KS_PVALUE_THRESHOLD})"
        )
        
    # 2. Check Dataset-Level Multivariate Drift
    if domain_auc > config.DOMAIN_AUC_THRESHOLD:
        retrain_recommended = True
        reasons.append(
            f"Significant multivariate shift detected. Domain classifier AUC = {domain_auc:.4f} "
            f"(threshold = {config.DOMAIN_AUC_THRESHOLD})"
        )
        
    # 3. Check Performance-Level Degradation
    if performance_results.get("performance_degradation", False):
        retrain_recommended = True
        reasons.append(performance_results.get("message", "Performance degradation detected."))
    elif not performance_results.get("labels_available", False) and performance_results.get("proxy_drift_detected", False):
        # We don't necessarily enforce strict retrain just on proxy, but we can recommend warning or flag it
        retrain_recommended = True
        reasons.append(
            f"Proxy performance shift detected in predictions. "
            f"KS comparison of output probabilities indicates a significant change."
        )
        
    if not retrain_recommended:
        reasons.append("All metrics are within acceptable thresholds. Model is stable.")
        
    # Prepare summary for logging
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    f1_val = performance_results.get("metrics", {}).get("f1", None)
    
    alert_summary = {
        "timestamp": timestamp,
        "batch_id": batch_id,
        "domain_auc": domain_auc,
        "univariate_flags_count": len(flagged_features),
        "flagged_features": ";".join(flagged_features),
        "labels_available": performance_results.get("labels_available", False),
        "f1_score": f1_val if f1_val is not None else "",
        "performance_degradation": performance_results.get("performance_degradation", False),
        "proxy_drift_detected": performance_results.get("proxy_drift_detected", False),
        "retrain_recommended": retrain_recommended,
        "reasons": " | ".join(reasons)
    }
    
    log_alert(alert_summary)
    
    return retrain_recommended, reasons, alert_summary

def log_alert(summary: Dict[str, Any]) -> None:
    """
    Logs the alert summary dict to a persistent CSV file.
    
    Args:
        summary: Dictionary containing alert summary fields.
    """
    log_path = config.ALERT_LOG_PATH
    log_path.parent.mkdir(exist_ok=True)
    
    file_exists = log_path.exists()
    
    fieldnames = [
        "timestamp",
        "batch_id",
        "domain_auc",
        "univariate_flags_count",
        "flagged_features",
        "labels_available",
        "f1_score",
        "performance_degradation",
        "proxy_drift_detected",
        "retrain_recommended",
        "reasons"
    ]
    
    with open(log_path, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(summary)
        
    print(f"Logged alert summary for batch '{summary['batch_id']}' to {log_path}")

def get_alert_history() -> List[Dict[str, Any]]:
    """
    Reads and returns the complete log history from the alert file.
    
    Returns:
        List of dictionaries containing historical alerts.
    """
    log_path = config.ALERT_LOG_PATH
    if not log_path.exists():
        return []
        
    history = []
    with open(log_path, "r", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            # Parse types for easier dashboard consumption
            row["domain_auc"] = float(row["domain_auc"]) if row["domain_auc"] else 0.5
            row["univariate_flags_count"] = int(row["univariate_flags_count"]) if row["univariate_flags_count"] else 0
            row["labels_available"] = row["labels_available"] == "True"
            row["f1_score"] = float(row["f1_score"]) if row["f1_score"] else None
            row["performance_degradation"] = row["performance_degradation"] == "True"
            row["proxy_drift_detected"] = row["proxy_drift_detected"] == "True"
            row["retrain_recommended"] = row["retrain_recommended"] == "True"
            history.append(row)
            
    return history
