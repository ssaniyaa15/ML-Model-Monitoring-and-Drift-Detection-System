import pytest
import numpy as np
import pandas as pd
from src.drift_multivariate import train_domain_classifier

def test_domain_classifier_stable():
    """Verify that domain classifier AUC is close to 0.5 when there is no drift."""
    np.random.seed(42)
    features = ["feat1", "feat2", "feat3"]
    
    # Generate reference and current from same distribution
    ref_data = np.random.normal(0, 1, size=(1000, 3))
    curr_data = np.random.normal(0, 1, size=(1000, 3))
    
    ref_df = pd.DataFrame(ref_data, columns=features)
    curr_df = pd.DataFrame(curr_data, columns=features)
    
    # Use 3 folds for speed in testing
    auc, importances = train_domain_classifier(ref_df, curr_df, features, n_splits=3)
    
    # AUC should be near 0.5 (meaning indistinguishable)
    assert 0.40 <= auc <= 0.65
    assert len(importances) == 3
    assert all(f in importances for f in features)

def test_domain_classifier_drifted():
    """Verify that domain classifier AUC is high and identifies the drifted feature."""
    np.random.seed(42)
    features = ["feat1", "feat2", "feat3"]
    
    # Generate reference
    ref_data = np.random.normal(0, 1, size=(1000, 3))
    ref_df = pd.DataFrame(ref_data, columns=features)
    
    # Generate current with extreme drift in feat1
    curr_data = np.random.normal(0, 1, size=(1000, 3))
    curr_data[:, 0] = curr_data[:, 0] + 3.0  # Shift feat1 mean by 3.0
    curr_df = pd.DataFrame(curr_data, columns=features)
    
    auc, importances = train_domain_classifier(ref_df, curr_df, features, n_splits=3)
    
    # AUC should be very high (highly distinguishable)
    assert auc > 0.85
    
    # feat1 should be the most important feature driving the classification (drift)
    assert list(importances.keys())[0] == "feat1"
    assert importances["feat1"] > importances["feat2"]
    assert importances["feat1"] > importances["feat3"]
