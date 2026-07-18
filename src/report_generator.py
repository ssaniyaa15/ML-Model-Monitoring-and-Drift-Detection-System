import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from src import config
from src.drift_univariate import analyze_univariate_drift
from src.drift_multivariate import train_domain_classifier
from src.performance_monitor import monitor_performance
from src.alert_engine import evaluate_alerts

def generate_batch_report(
    batch_id: str,
    current_df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame] = None,
    save_to_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Runs the full monitoring pipeline on a single batch of current data.
    
    The pipeline executes:
        1. Univariate drift analysis (KS, PSI, dual flags per feature).
        2. Multivariate drift analysis (Domain Classifier AUC-ROC and feature importances).
        3. Model performance evaluation (Accuracy, F1, degradation check or prediction proxy shift).
        4. Alert evaluation (checks thresholds and logs final retrain recommendation).
        
    Args:
        batch_id: Unique identifier for the batch (e.g. filename).
        current_df: Current batch dataframe to analyze.
        reference_df: Optional reference dataframe. If not provided, it is loaded from config path.
        save_to_dir: Optional directory path to save the generated report as a JSON file.
        
    Returns:
        A dictionary report summarizing the batch analysis.
    """
    print(f"Generating monitoring report for batch '{batch_id}'...")
    
    # Load reference data if not provided
    if reference_df is None:
        if not config.REFERENCE_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Reference dataset not found at {config.REFERENCE_DATA_PATH}. "
                "Ensure data prep and baseline training have been completed."
            )
        reference_df = pd.read_csv(config.REFERENCE_DATA_PATH)
        
    # 1. Univariate Drift
    univariate_results = analyze_univariate_drift(
        reference_df, 
        current_df, 
        config.MONITORED_FEATURES
    )
    
    # 2. Multivariate Drift (Domain Classifier)
    domain_auc, feature_importances = train_domain_classifier(
        reference_df, 
        current_df, 
        config.MONITORED_FEATURES
    )
    
    # 3. Performance Monitor
    performance_results = monitor_performance(current_df, reference_df)
    
    # 4. Alert Engine
    retrain_recommended, reasons, alert_summary = evaluate_alerts(
        batch_id,
        univariate_results,
        domain_auc,
        performance_results
    )
    
    # Assemble comprehensive report
    report = {
        "batch_id": batch_id,
        "timestamp": alert_summary["timestamp"],
        "univariate": univariate_results,
        "multivariate": {
            "domain_classifier_auc": domain_auc,
            "feature_importances": feature_importances
        },
        "performance": performance_results,
        "alert": {
            "retrain_recommended": retrain_recommended,
            "reasons": reasons
        }
    }
    
    # Save report to JSON file if directory is specified
    if save_to_dir is not None:
        save_path = Path(save_to_dir)
        save_path.mkdir(exist_ok=True)
        report_file = save_path / f"report_{batch_id}.json"
        
        with open(report_file, "w") as f:
            json.dump(report, f, indent=4)
        print(f"Report saved to {report_file}")
        
    return report

if __name__ == "__main__":
    # Script execution example
    if config.REFERENCE_DATA_PATH.exists():
        ref = pd.read_csv(config.REFERENCE_DATA_PATH)
        # Test report generation on Batch 1
        batch1_path = config.CURRENT_BATCHES_DIR / "batch_1_no_drift.csv"
        if batch1_path.exists():
            batch = pd.read_csv(batch1_path)
            rep = generate_batch_report("batch_1_no_drift", batch, ref)
            print("Successfully completed test report generation!")
            print(f"Retrain Recommended: {rep['alert']['retrain_recommended']}")
        else:
            print(f"Test batch not found at {batch1_path}. Run prepare_data.py first.")
    else:
        print("Reference data not found. Run prepare_data.py and train baseline first.")
