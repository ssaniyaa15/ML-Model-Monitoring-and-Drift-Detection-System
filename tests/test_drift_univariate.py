import pytest
import numpy as np
import pandas as pd
from src.drift_univariate import calculate_ks_test, calculate_psi, analyze_univariate_drift

def test_calculate_ks_test_stable():
    """Verify KS-test on identical distributions has a high p-value (no drift)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(0, 1, 1000))
    curr = pd.Series(np.random.normal(0, 1, 1000))
    
    stat, p_value = calculate_ks_test(ref, curr)
    
    assert stat < 0.1
    assert p_value > 0.05

def test_calculate_ks_test_drifted():
    """Verify KS-test on shifted distributions has a low p-value (drift detected)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(0, 1, 1000))
    curr = pd.Series(np.random.normal(1.5, 1, 1000)) # mean shifted by 1.5
    
    stat, p_value = calculate_ks_test(ref, curr)
    
    assert stat > 0.3
    assert p_value < 0.01

def test_calculate_psi_stable():
    """Verify PSI on identical distributions is low (PSI < 0.1)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(0, 1, 2000))
    curr = pd.Series(np.random.normal(0, 1, 2000))
    
    psi_score = calculate_psi(ref, curr)
    
    assert psi_score < 0.1

def test_calculate_psi_drifted():
    """Verify PSI on shifted distributions is high (PSI > 0.25)."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(0, 1, 2000))
    curr = pd.Series(np.random.normal(1.0, 1, 2000)) # mean shifted by 1.0
    
    psi_score = calculate_psi(ref, curr)
    
    assert psi_score > 0.25

def test_dual_condition_rule():
    """
    Verify that the dual-condition rule prevents false alarms.
    - An extremely small shift in a huge dataset will have p-value < 0.05 (statistically significant),
      but PSI < 0.1 (not practically significant).
    - It should NOT be flagged as drift by analyze_univariate_drift.
    """
    np.random.seed(42)
    # Huge sample size makes KS extremely sensitive to tiny shifts
    ref = pd.Series(np.random.normal(0, 1, 15000))
    curr = pd.Series(np.random.normal(0.04, 1, 15000)) # very tiny shift (0.04 std dev)
    
    # Verify KS flags it, but PSI doesn't
    ks_stat, ks_pvalue = calculate_ks_test(ref, curr)
    psi_score = calculate_psi(ref, curr)
    
    assert ks_pvalue < 0.05  # KS flags it
    assert psi_score < 0.1   # PSI indicates stability
    
    # Run through analyze_univariate_drift
    ref_df = pd.DataFrame({"feat": ref})
    curr_df = pd.DataFrame({"feat": curr})
    
    results = analyze_univariate_drift(ref_df, curr_df, ["feat"])
    
    assert len(results) == 1
    assert results[0]["drift_flag"] is False  # Dual condition saved us!
    
    # Now run a real drift where both conditions are met
    curr_drifted = pd.Series(np.random.normal(1.0, 1, 15000))
    curr_drifted_df = pd.DataFrame({"feat": curr_drifted})
    
    results_drifted = analyze_univariate_drift(ref_df, curr_drifted_df, ["feat"])
    assert results_drifted[0]["drift_flag"] is True  # Flags correctly
