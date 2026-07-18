import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from typing import Dict, List, Any, Tuple

from src import config

def train_domain_classifier(
    reference_df: pd.DataFrame, 
    current_df: pd.DataFrame, 
    features: List[str],
    n_splits: int = 5
) -> Tuple[float, Dict[str, float]]:
    """
    Trains a domain classifier (binary Random Forest) to distinguish between reference and current data.
    
    Methodology:
    - Reference data is labeled as 0 (source distribution).
    - Current data is labeled as 1 (target distribution).
    - Features are imputed to handle missing values self-containedly.
    - A binary classifier is trained using Stratified K-Fold cross-validation.
    - We compute the mean AUC-ROC across folds.
      - AUC ~ 0.5 implies reference and current datasets are indistinguishable (no multivariate drift).
      - AUC > 0.75 implies they are highly distinguishable (significant multivariate drift).
    - A final model is fit on the full data to extract feature importances representing drift drivers.
    
    Args:
        reference_df: Reference baseline dataset.
        current_df: Current batch dataset to inspect.
        features: List of features to use for training.
        n_splits: Number of cross-validation folds.
        
    Returns:
        A tuple of:
          - Mean cross-validated AUC-ROC score (float).
          - Dictionary of feature importances mapping feature names to importance scores.
    """
    # Verify both dataframes are non-empty
    if reference_df.empty or current_df.empty:
        return 0.5, {f: 0.0 for f in features}
        
    # Extract features, ensuring they exist in both dataframes
    valid_features = [f for f in features if f in reference_df.columns and f in current_df.columns]
    if len(valid_features) == 0:
        raise ValueError("None of the specified features exist in both reference and current dataframes.")
        
    ref_x = reference_df[valid_features].copy()
    curr_x = current_df[valid_features].copy()
    
    # Add domain labels (0 = reference, 1 = current)
    ref_x["domain_label"] = 0
    curr_x["domain_label"] = 1
    
    # Combine datasets
    combined = pd.concat([ref_x, curr_x], axis=0, ignore_index=True)
    X = combined[valid_features]
    y = combined["domain_label"]
    
    # Impute missing values
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=valid_features)
    
    # Stratified K-Fold CV to compute robust AUC-ROC
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    auc_scores = []
    
    for train_idx, val_idx in skf.split(X_imputed, y):
        X_train, X_val = X_imputed.iloc[train_idx], X_imputed.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Simple, fast classifier with max depth to prevent overfitting on noise
        clf = RandomForestClassifier(
            n_estimators=50, 
            max_depth=5, 
            random_state=42, 
            class_weight="balanced", 
            n_jobs=-1
        )
        clf.fit(X_train, y_train)
        
        # Predict probability of being "current data" (class 1)
        y_prob = clf.predict_proba(X_val)[:, 1]
        
        try:
            auc = roc_auc_score(y_val, y_prob)
            auc_scores.append(auc)
        except ValueError:
            # Under extreme conditions (e.g. single class), default AUC to 0.5
            auc_scores.append(0.5)
            
    mean_auc = float(np.mean(auc_scores))
    
    # Fit final model on full combined dataset to extract feature importances
    final_clf = RandomForestClassifier(
        n_estimators=50, 
        max_depth=5, 
        random_state=42, 
        class_weight="balanced", 
        n_jobs=-1
    )
    final_clf.fit(X_imputed, y)
    
    # Sort feature importances
    importances = final_clf.feature_importances_
    feature_importances = {
        feature: float(importance) 
        for feature, importance in zip(valid_features, importances)
    }
    # Sort descending
    sorted_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))
    
    return mean_auc, sorted_importances
