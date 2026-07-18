import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from typing import Dict, List, Any

from src import config

def calculate_ks_test(reference_series: pd.Series, current_series: pd.Series) -> tuple[float, float]:
    """
    Computes the Kolmogorov-Smirnov test statistic and p-value between two distributions.
    
    The KS test is a non-parametric test comparing the cumulative distribution functions (CDFs)
    of two samples to determine if they come from the same underlying distribution.
    
    Args:
        reference_series: Baseline reference feature data.
        current_series: Incoming batch feature data.
        
    Returns:
        Tuple of (ks_statistic, p_value).
    """
    # Drop missing values for statistical tests
    ref = reference_series.dropna()
    curr = current_series.dropna()
    
    if len(ref) == 0 or len(curr) == 0:
        return 0.0, 1.0
        
    res = ks_2samp(ref, curr)
    return float(res.statistic), float(res.pvalue)

def calculate_psi(reference_series: pd.Series, current_series: pd.Series, num_bins: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) comparing actual (current) to expected (reference).
    
    PSI formula:
        PSI = sum( (Actual_i - Expected_i) * ln(Actual_i / Expected_i) )
    
    Binning Strategy:
        1. Decile-based binning (quantile split) on the reference dataset to capture baseline distribution.
        2. Adjust bin boundaries to handle duplicate edges (e.g. features with high zeros/low cardinality).
        3. Extend boundaries to (-inf, inf) so that out-of-bounds current batch values are correctly binned.
        4. Apply epsilon smoothing (1e-4) to avoid log-of-zero and division-by-zero errors.
        
    Args:
        reference_series: Expected (training-time) distribution.
        current_series: Actual (monitored) distribution.
        num_bins: Target number of bins (default: 10).
        
    Returns:
        The calculated PSI score.
    """
    ref = reference_series.dropna()
    curr = current_series.dropna()
    
    if len(ref) == 0 or len(curr) == 0:
        return 0.0
        
    # Get bin edges using quantiles from reference data
    quantiles = np.linspace(0, 1, num_bins + 1)
    bin_edges = np.quantile(ref, quantiles)
    
    # Handle duplicates in quantile bin edges (common for sparse/count features)
    bin_edges = np.unique(bin_edges)
    
    # If the feature has no variance (min == max), create dummy edges
    if len(bin_edges) < 2:
        bin_edges = np.array([bin_edges[0] - 1.0, bin_edges[0] + 1.0])
        
    # Adjust outer bounds to handle out-of-range values in the current batch
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    # Categorize data into bins
    ref_bins = pd.cut(ref, bins=bin_edges, include_lowest=True)
    curr_bins = pd.cut(curr, bins=bin_edges, include_lowest=True)
    
    # Count frequencies
    ref_counts = ref_bins.value_counts(sort=False).values
    curr_counts = curr_bins.value_counts(sort=False).values
    
    # Convert to proportions
    ref_props = ref_counts / len(ref)
    curr_props = curr_counts / len(curr)
    
    # Epsilon smoothing (Laplace/Additive) to prevent division by zero or log(0)
    eps = 1e-4
    ref_props = (ref_props + eps) / (1.0 + eps * len(ref_props))
    curr_props = (curr_props + eps) / (1.0 + eps * len(curr_props))
    
    # Calculate PSI
    psi_value = np.sum((curr_props - ref_props) * np.log(curr_props / ref_props))
    return float(psi_value)

def analyze_univariate_drift(
    reference_df: pd.DataFrame, 
    current_df: pd.DataFrame, 
    features: List[str]
) -> List[Dict[str, Any]]:
    """
    Performs univariate drift analysis (KS and PSI) across a list of features.
    
    A dual-condition rule determines drift:
        drift_flag = (ks_pvalue < KS_PVALUE_THRESHOLD) AND (psi_score > PSI_THRESHOLD)
        
    Why dual-condition?
    - KS test is highly sensitive to minor distribution shifts in large datasets.
    - PSI quantifies the magnitude of the shift but is less rigorous on sample noise.
    - Requiring both reduces false positive alerts (nuisance alerts) in production.
    
    Args:
        reference_df: Reference baseline dataframe.
        current_df: Current monitoring batch dataframe.
        features: List of feature columns to analyze.
        
    Returns:
        A list of dictionaries containing drift metrics and flags for each feature.
    """
    results = []
    
    for feature in features:
        # Handle edge case: missing column in either dataframe
        if feature not in reference_df.columns or feature not in current_df.columns:
            results.append({
                "feature_name": feature,
                "ks_stat": 0.0,
                "ks_pvalue": 1.0,
                "psi_score": 0.0,
                "drift_flag": False,
                "status": "error: column missing"
            })
            continue
            
        ref_series = reference_df[feature]
        curr_series = current_df[feature]
        
        # Run tests
        try:
            ks_stat, ks_pvalue = calculate_ks_test(ref_series, curr_series)
            psi_score = calculate_psi(ref_series, curr_series)
            
            # Dual-condition rule
            drift_flag = (ks_pvalue < config.KS_PVALUE_THRESHOLD) and (psi_score > config.PSI_THRESHOLD)
            
            results.append({
                "feature_name": feature,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "psi_score": psi_score,
                "drift_flag": bool(drift_flag),
                "status": "success"
            })
        except Exception as e:
            results.append({
                "feature_name": feature,
                "ks_stat": 0.0,
                "ks_pvalue": 1.0,
                "psi_score": 0.0,
                "drift_flag": False,
                "status": f"error: {str(e)}"
            })
            
    return results
