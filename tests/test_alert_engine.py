import pytest
from pathlib import Path
from src import config
from src.alert_engine import evaluate_alerts, get_alert_history

def test_evaluate_alerts_stable(tmp_path):
    """Verify that when no thresholds are exceeded, retraining is NOT recommended."""
    # Temporarily override log path to sandboxed folder
    test_log_path = tmp_path / "test_alerts.csv"
    original_log_path = config.ALERT_LOG_PATH
    config.ALERT_LOG_PATH = test_log_path
    
    try:
        univariate_res = [
            {"feature_name": "feat1", "drift_flag": False},
            {"feature_name": "feat2", "drift_flag": False}
        ]
        domain_auc = 0.52
        performance_res = {
            "labels_available": True,
            "performance_degradation": False,
            "metrics": {"f1": 0.85},
            "message": "Performance is stable."
        }
        
        retrain_recommended, reasons, summary = evaluate_alerts(
            "test_batch_stable", univariate_res, domain_auc, performance_res
        )
        
        assert retrain_recommended is False
        assert "All metrics are within acceptable thresholds" in reasons[0]
        assert test_log_path.exists()
        
        # Verify history retrieval works
        history = get_alert_history()
        assert len(history) == 1
        assert history[0]["batch_id"] == "test_batch_stable"
        assert history[0]["retrain_recommended"] is False
        
    finally:
        config.ALERT_LOG_PATH = original_log_path

def test_evaluate_alerts_univariate_drift(tmp_path):
    """Verify retraining is recommended when feature drift is detected."""
    test_log_path = tmp_path / "test_alerts.csv"
    original_log_path = config.ALERT_LOG_PATH
    config.ALERT_LOG_PATH = test_log_path
    
    try:
        univariate_res = [
            {"feature_name": "feat1", "drift_flag": True}, # feature drift flagged
            {"feature_name": "feat2", "drift_flag": False}
        ]
        domain_auc = 0.55
        performance_res = {
            "labels_available": True,
            "performance_degradation": False,
            "metrics": {"f1": 0.84},
            "message": "Performance is stable."
        }
        
        retrain_recommended, reasons, summary = evaluate_alerts(
            "test_batch_uni_drift", univariate_res, domain_auc, performance_res
        )
        
        assert retrain_recommended is True
        assert any("Feature-level drift detected" in r for r in reasons)
        
        history = get_alert_history()
        assert len(history) == 1
        assert history[0]["batch_id"] == "test_batch_uni_drift"
        assert history[0]["retrain_recommended"] is True
        assert history[0]["flagged_features"] == "feat1"
        
    finally:
        config.ALERT_LOG_PATH = original_log_path

def test_evaluate_alerts_multivariate_drift(tmp_path):
    """Verify retraining is recommended when domain classifier AUC exceeds threshold."""
    test_log_path = tmp_path / "test_alerts.csv"
    original_log_path = config.ALERT_LOG_PATH
    config.ALERT_LOG_PATH = test_log_path
    
    try:
        univariate_res = [
            {"feature_name": "feat1", "drift_flag": False},
            {"feature_name": "feat2", "drift_flag": False}
        ]
        domain_auc = 0.82 # Above 0.75 threshold
        performance_res = {
            "labels_available": True,
            "performance_degradation": False,
            "metrics": {"f1": 0.85},
            "message": "Performance is stable."
        }
        
        retrain_recommended, reasons, _ = evaluate_alerts(
            "test_batch_multi_drift", univariate_res, domain_auc, performance_res
        )
        
        assert retrain_recommended is True
        assert any("Significant multivariate shift" in r for r in reasons)
        
    finally:
        config.ALERT_LOG_PATH = original_log_path

def test_evaluate_alerts_performance_degradation(tmp_path):
    """Verify retraining is recommended when performance decays."""
    test_log_path = tmp_path / "test_alerts.csv"
    original_log_path = config.ALERT_LOG_PATH
    config.ALERT_LOG_PATH = test_log_path
    
    try:
        univariate_res = [
            {"feature_name": "feat1", "drift_flag": False},
            {"feature_name": "feat2", "drift_flag": False}
        ]
        domain_auc = 0.55
        performance_res = {
            "labels_available": True,
            "performance_degradation": True, # degradation flagged
            "metrics": {"f1": 0.72},
            "message": "F1-score degraded by 13.00%."
        }
        
        retrain_recommended, reasons, _ = evaluate_alerts(
            "test_batch_perf_decay", univariate_res, domain_auc, performance_res
        )
        
        assert retrain_recommended is True
        assert any("degraded" in r for r in reasons)
        
    finally:
        config.ALERT_LOG_PATH = original_log_path
