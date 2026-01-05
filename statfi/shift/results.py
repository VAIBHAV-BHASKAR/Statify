"""
Result dataclasses for Shift Detection module.

Contains TemporalShiftResult and GroupShiftResult for storing
and presenting shift detection analysis results.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd


@dataclass
class TemporalShiftResult:
    """
    Results from temporal shift detection.
    
    Attributes
    ----------
    windows : List[Tuple[datetime, datetime]]
        Time window boundaries as (start, end) tuples.
    importance_per_window : np.ndarray
        Feature importance values per window. Shape: (n_windows, n_features)
    ci_per_window : np.ndarray
        Confidence intervals per window. Shape: (n_windows, n_features, 2)
    drift_scores : np.ndarray
        Drift scores between consecutive windows. Shape: (n_windows-1, n_features)
    p_values : np.ndarray
        P-values for drift tests. Shape: (n_windows-1, n_features)
    adjusted_p_values : np.ndarray
        P-values after multiple testing correction. Shape: (n_windows-1, n_features)
    significant_drift : Dict[str, List[int]]
        Mapping of feature names to window indices where significant drift occurred.
    feature_names : Optional[List[str]]
        Names of features, if provided.
    alpha : float
        Significance level used for drift detection.
    correction_method : str
        Multiple testing correction method used.
    """
    windows: List[Tuple[datetime, datetime]]
    importance_per_window: np.ndarray
    ci_per_window: np.ndarray
    drift_scores: np.ndarray
    p_values: np.ndarray
    adjusted_p_values: np.ndarray
    significant_drift: Dict[str, List[int]]
    feature_names: Optional[List[str]] = None
    alpha: float = 0.05
    correction_method: str = "fdr_bh"

    def summary(self) -> str:
        """
        Generate a human-readable summary of temporal shift results.
        
        Returns
        -------
        str
            Summary string describing the temporal shift analysis.
        """
        n_windows = len(self.windows)
        n_features = self.importance_per_window.shape[1]
        n_drifting = len([f for f, w in self.significant_drift.items() if len(w) > 0])
        
        lines = [
            "Temporal Shift Detection Results",
            "=" * 40,
            f"Number of time windows: {n_windows}",
            f"Number of features: {n_features}",
            f"Significance level (alpha): {self.alpha}",
            f"Multiple testing correction: {self.correction_method}",
            "",
            f"Features with significant drift: {n_drifting}/{n_features}",
        ]
        
        if n_drifting > 0:
            lines.append("")
            lines.append("Drifting features:")
            for feat, windows in self.significant_drift.items():
                if len(windows) > 0:
                    lines.append(f"  - {feat}: drift in windows {windows}")
        
        return "\n".join(lines)
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert results to a pandas DataFrame.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with importance values, drift scores, and p-values
            for each feature and window.
        """
        n_windows = len(self.windows)
        n_features = self.importance_per_window.shape[1]
        
        feature_names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
        
        records = []
        for w_idx in range(n_windows):
            window_start, window_end = self.windows[w_idx]
            for f_idx, feat_name in enumerate(feature_names):
                record = {
                    "window_idx": w_idx,
                    "window_start": window_start,
                    "window_end": window_end,
                    "feature": feat_name,
                    "importance": self.importance_per_window[w_idx, f_idx],
                    "ci_lower": self.ci_per_window[w_idx, f_idx, 0],
                    "ci_upper": self.ci_per_window[w_idx, f_idx, 1],
                }
                
                # Add drift info for windows after the first
                if w_idx > 0:
                    record["drift_score"] = self.drift_scores[w_idx - 1, f_idx]
                    record["p_value"] = self.p_values[w_idx - 1, f_idx]
                    record["adjusted_p_value"] = self.adjusted_p_values[w_idx - 1, f_idx]
                    record["significant_drift"] = self.adjusted_p_values[w_idx - 1, f_idx] < self.alpha
                else:
                    record["drift_score"] = np.nan
                    record["p_value"] = np.nan
                    record["adjusted_p_value"] = np.nan
                    record["significant_drift"] = False
                
                records.append(record)
        
        return pd.DataFrame(records)


@dataclass
class GroupShiftResult:
    """
    Results from group-based shift detection.
    
    Attributes
    ----------
    groups : List[str]
        Names of the groups analyzed.
    importance_per_group : Dict[str, np.ndarray]
        Mapping of group name to importance array. Shape per array: (n_features,)
    ci_per_group : Dict[str, np.ndarray]
        Mapping of group name to CI array. Shape per array: (n_features, 2)
    pairwise_tests : Dict[Tuple[str, str], Dict]
        Mapping of group pairs to test results containing statistic, p_value, etc.
    omnibus_test : Optional[Dict]
        ANOVA-like omnibus test result if >2 groups, None otherwise.
    effect_sizes : Dict[Tuple[str, str], np.ndarray]
        Pairwise effect sizes. Shape per array: (n_features,)
    significant_features : Dict[str, List[Tuple[str, str]]]
        Mapping of feature names to list of group pairs with significant differences.
    feature_names : Optional[List[str]]
        Names of features, if provided.
    alpha : float
        Significance level used for testing.
    correction_method : str
        Multiple testing correction method used.
    """
    groups: List[str]
    importance_per_group: Dict[str, np.ndarray]
    ci_per_group: Dict[str, np.ndarray]
    pairwise_tests: Dict[Tuple[str, str], Dict]
    omnibus_test: Optional[Dict]
    effect_sizes: Dict[Tuple[str, str], np.ndarray]
    significant_features: Dict[str, List[Tuple[str, str]]]
    feature_names: Optional[List[str]] = None
    alpha: float = 0.05
    correction_method: str = "fdr_bh"
    
    def summary(self) -> str:
        """
        Generate a human-readable summary of group shift results.
        
        Returns
        -------
        str
            Summary string describing the group shift analysis.
        """
        n_groups = len(self.groups)
        n_features = len(next(iter(self.importance_per_group.values())))
        n_significant = len([f for f, pairs in self.significant_features.items() if len(pairs) > 0])
        
        lines = [
            "Group Shift Detection Results",
            "=" * 40,
            f"Number of groups: {n_groups}",
            f"Groups: {', '.join(self.groups)}",
            f"Number of features: {n_features}",
            f"Significance level (alpha): {self.alpha}",
            f"Multiple testing correction: {self.correction_method}",
        ]
        
        if self.omnibus_test is not None:
            lines.append("")
            lines.append("Omnibus test (ANOVA-like):")
            lines.append(f"  Statistic: {self.omnibus_test.get('statistic', 'N/A'):.4f}")
            lines.append(f"  P-value: {self.omnibus_test.get('p_value', 'N/A'):.4f}")
        
        lines.append("")
        lines.append(f"Features with significant group differences: {n_significant}/{n_features}")
        
        if n_significant > 0:
            lines.append("")
            lines.append("Significant features:")
            for feat, pairs in self.significant_features.items():
                if len(pairs) > 0:
                    pair_strs = [f"({g1} vs {g2})" for g1, g2 in pairs]
                    lines.append(f"  - {feat}: {', '.join(pair_strs)}")
        
        return "\n".join(lines)
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert results to a pandas DataFrame.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with importance values and confidence intervals
            for each feature and group.
        """
        n_features = len(next(iter(self.importance_per_group.values())))
        feature_names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
        
        records = []
        for group in self.groups:
            importance = self.importance_per_group[group]
            ci = self.ci_per_group[group]
            
            for f_idx, feat_name in enumerate(feature_names):
                record = {
                    "group": group,
                    "feature": feat_name,
                    "importance": importance[f_idx],
                    "ci_lower": ci[f_idx, 0],
                    "ci_upper": ci[f_idx, 1],
                }
                records.append(record)
        
        return pd.DataFrame(records)
