"""
StatFI: Statistical Feature Importance Framework
================================================

This file provides a consolidated reference of the key source code components
for the StatFI framework. The full implementation is organized in the following
module structure:

    statfi/
    ├── __init__.py
    ├── core/
    │   ├── bootstrap.py      # BootstrapEstimator class
    │   ├── importance.py     # ImportanceComputer class
    │   └── config.py         # Configuration classes
    ├── consensus/
    │   ├── aggregator.py     # ConsensusAggregator class
    │   └── results.py        # ConsensusResult, AgreementResult
    ├── shift/
    │   ├── detector.py       # ShiftDetector class
    │   └── results.py        # TemporalShiftResult, GroupShiftResult
    ├── adaptive/
    │   └── estimator.py      # AdaptiveBootstrapEstimator class
    └── utils/
        ├── validators.py     # Input validation functions
        ├── parallel.py       # Parallel execution utilities
        └── logging.py        # Logging configuration

Below are the key class implementations with their core methods.
"""

# =============================================================================
# IMPORTS
# =============================================================================
import numpy as np
import pandas as pd
from typing import Optional, Union, Dict, List, Tuple, Any
from dataclasses import dataclass
from scipy import stats
from statsmodels.stats.multitest import multipletests


# =============================================================================
# RESULT DATACLASSES
# =============================================================================

@dataclass
class ConsensusResult:
    """Results from multi-model consensus analysis."""
    model_names: List[str]
    consensus_importance: np.ndarray
    consensus_ci: np.ndarray
    heterogeneity_i2: np.ndarray
    heterogeneity_q: np.ndarray
    heterogeneity_p: np.ndarray
    model_weights: np.ndarray
    per_model_importance: Dict[str, np.ndarray]
    per_model_ci: Dict[str, np.ndarray]
    high_heterogeneity_warning: List[str]
    feature_names: Optional[List[str]] = None
    meta_method: str = "reml"

    def summary(self) -> str:
        """Generate human-readable summary."""
        n_models = len(self.model_names)
        n_features = len(self.consensus_importance)
        mean_i2 = np.mean(self.heterogeneity_i2)
        
        lines = [
            "Multi-Model Consensus Results",
            "=" * 40,
            f"Number of models: {n_models}",
            f"Models: {', '.join(self.model_names)}",
            f"Mean heterogeneity (I²): {mean_i2:.1f}%",
        ]
        return "\n".join(lines)
    
    def ranking(self) -> pd.DataFrame:
        """Get feature ranking by consensus importance."""
        n_features = len(self.consensus_importance)
        feature_names = self.feature_names or [f"feature_{i}" for i in range(n_features)]
        sorted_indices = np.argsort(-np.abs(self.consensus_importance))
        
        records = []
        for rank, idx in enumerate(sorted_indices, start=1):
            records.append({
                "rank": rank,
                "feature": feature_names[idx],
                "importance": self.consensus_importance[idx],
                "ci_lower": self.consensus_ci[idx, 0],
                "ci_upper": self.consensus_ci[idx, 1],
                "heterogeneity_i2": self.heterogeneity_i2[idx],
            })
        return pd.DataFrame(records)


@dataclass
class TemporalShiftResult:
    """Results from temporal shift detection."""
    windows: List[Tuple[Any, Any]]
    importance_per_window: np.ndarray
    ci_per_window: np.ndarray
    drift_scores: np.ndarray
    p_values: np.ndarray
    adjusted_p_values: np.ndarray
    significant_drift: Dict[str, List[int]]
    feature_names: Optional[List[str]] = None
    alpha: float = 0.05


@dataclass
class GroupShiftResult:
    """Results from group-based shift detection."""
    groups: List[str]
    importance_per_group: Dict[str, np.ndarray]
    ci_per_group: Dict[str, np.ndarray]
    pairwise_tests: Dict[Tuple[str, str], Dict]
    omnibus_test: Optional[Dict]
    effect_sizes: Dict[Tuple[str, str], np.ndarray]
    significant_features: Dict[str, List[Tuple[str, str]]]


# =============================================================================
# CONSENSUS AGGREGATOR
# =============================================================================

class ConsensusAggregator:
    """
    Aggregate feature importance across multiple model types.
    
    Uses random-effects meta-analysis to combine estimates while
    accounting for between-model heterogeneity.
    """
    
    VALID_META_METHODS = {'reml', 'dl', 'pm'}
    
    def __init__(
        self,
        meta_method: str = 'reml',
        n_bootstrap: int = 500,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ):
        if meta_method not in self.VALID_META_METHODS:
            raise ValueError(f"Invalid meta_method '{meta_method}'")
        
        self.meta_method = meta_method
        self.n_bootstrap = n_bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        
        # Attributes set during fitting
        self.model_names_: List[str] = []
        self.per_model_importance_: Dict[str, np.ndarray] = {}
        self.per_model_ci_: Dict[str, np.ndarray] = {}
        self.per_model_variance_: Dict[str, np.ndarray] = {}
        self.feature_names_: Optional[List[str]] = None
        self.n_features_: Optional[int] = None
        self.is_fitted_: bool = False

    def fit(
        self,
        model_classes: List[type],
        X: np.ndarray,
        y: np.ndarray,
        model_params: Optional[List[Dict]] = None,
        importance_method: str = 'permutation',
        feature_names: Optional[List[str]] = None
    ) -> 'ConsensusAggregator':
        """Fit multiple models and compute bootstrap importance for each."""
        # Implementation fits each model using BootstrapEstimator
        # and stores per-model importance, CI, and variance
        self.is_fitted_ = True
        return self
    
    def _meta_analyze(self) -> Tuple:
        """
        Perform random-effects meta-analysis across models.
        
        Returns consensus importance, CI, heterogeneity stats, and weights.
        """
        n_models = len(self.model_names_)
        n_features = self.n_features_
        
        # Stack importance and variance arrays
        importance_matrix = np.array([
            self.per_model_importance_[name] for name in self.model_names_
        ])
        variance_matrix = np.array([
            self.per_model_variance_[name] for name in self.model_names_
        ])
        
        consensus_importance = np.zeros(n_features)
        consensus_ci = np.zeros((n_features, 2))
        heterogeneity_i2 = np.zeros(n_features)
        model_weights = np.zeros((n_models, n_features))
        
        for f_idx in range(n_features):
            effects = importance_matrix[:, f_idx]
            variances = np.maximum(variance_matrix[:, f_idx], 1e-10)
            
            # Fixed-effect weights and estimate
            w_fixed = 1.0 / variances
            theta_fixed = np.sum(w_fixed * effects) / np.sum(w_fixed)
            
            # Cochran's Q statistic
            Q = np.sum(w_fixed * (effects - theta_fixed) ** 2)
            df = n_models - 1
            
            # Estimate tau² (between-study variance)
            tau2 = self._estimate_tau2_dl(Q, w_fixed, df)
            
            # Random-effects weights
            w_random = 1.0 / (variances + tau2)
            w_sum = np.sum(w_random)
            w_normalized = w_random / w_sum
            
            # Consensus estimate
            theta_random = np.sum(w_normalized * effects)
            se_random = np.sqrt(1.0 / w_sum)
            
            # 95% CI
            z = stats.norm.ppf(0.975)
            consensus_importance[f_idx] = theta_random
            consensus_ci[f_idx] = [theta_random - z*se_random, theta_random + z*se_random]
            
            # I² statistic
            heterogeneity_i2[f_idx] = max(0, (Q - df) / Q * 100) if Q > 0 else 0
            model_weights[:, f_idx] = w_normalized
        
        return consensus_importance, consensus_ci, heterogeneity_i2, model_weights
    
    def _estimate_tau2_dl(self, Q: float, w: np.ndarray, df: int) -> float:
        """DerSimonian-Laird estimator for between-study variance."""
        if df <= 0:
            return 0.0
        w_sum = np.sum(w)
        C = w_sum - np.sum(w ** 2) / w_sum
        return max(0, (Q - df) / C)
    
    def consensus_importance(self) -> ConsensusResult:
        """Get aggregated importance with uncertainty."""
        consensus_imp, consensus_ci, het_i2, weights = self._meta_analyze()
        
        # Identify high heterogeneity features
        high_het = [self.feature_names_[i] for i in range(self.n_features_) 
                    if het_i2[i] > 75]
        
        return ConsensusResult(
            model_names=self.model_names_,
            consensus_importance=consensus_imp,
            consensus_ci=consensus_ci,
            heterogeneity_i2=het_i2,
            heterogeneity_q=np.zeros(self.n_features_),  # Simplified
            heterogeneity_p=np.zeros(self.n_features_),
            model_weights=weights,
            per_model_importance=self.per_model_importance_,
            per_model_ci=self.per_model_ci_,
            high_heterogeneity_warning=high_het,
            feature_names=self.feature_names_,
            meta_method=self.meta_method
        )


# =============================================================================
# SHIFT DETECTOR
# =============================================================================

class ShiftDetector:
    """
    Detect temporal and distributional shifts in feature importance.
    
    Provides methods to detect when feature importance changes significantly
    over time or across subpopulations.
    """
    
    VALID_TEST_METHODS = {'ks', 'permutation', 'mmd'}
    VALID_CORRECTIONS = {'fdr_bh', 'bonferroni', 'holm', 'none'}
    
    def __init__(
        self,
        test_method: str = 'ks',
        alpha: float = 0.05,
        correction: str = 'fdr_bh',
        n_bootstrap: int = 500,
        random_state: Optional[int] = None
    ):
        self.test_method = test_method
        self.alpha = alpha
        self.correction = correction
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
    
    def drift_score(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute drift score between two importance distributions.
        
        Returns (statistic, p_value). The test is symmetric.
        """
        dist1 = np.asarray(dist1).ravel()
        dist2 = np.asarray(dist2).ravel()
        
        if self.test_method == 'ks':
            statistic, p_value = stats.ks_2samp(dist1, dist2)
            return float(statistic), float(p_value)
        
        elif self.test_method == 'permutation':
            return self._permutation_test(dist1, dist2)
        
        elif self.test_method == 'mmd':
            return self._mmd_test(dist1, dist2)
    
    def _permutation_test(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray,
        n_permutations: int = 1000
    ) -> Tuple[float, float]:
        """Permutation test for mean difference."""
        observed_diff = abs(np.mean(dist1) - np.mean(dist2))
        combined = np.concatenate([dist1, dist2])
        n1 = len(dist1)
        
        count = 0
        rng = np.random.RandomState(self.random_state)
        
        for _ in range(n_permutations):
            rng.shuffle(combined)
            perm_diff = abs(np.mean(combined[:n1]) - np.mean(combined[n1:]))
            if perm_diff >= observed_diff:
                count += 1
        
        p_value = (count + 1) / (n_permutations + 1)
        return float(observed_diff), float(p_value)
    
    def _partition_by_time(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        window_size: int
    ) -> List[Tuple]:
        """Partition data into time windows."""
        n_samples = len(timestamps)
        sort_idx = np.argsort(timestamps)
        X_sorted, y_sorted = X[sort_idx], y[sort_idx]
        timestamps_sorted = timestamps[sort_idx]
        
        partitions = []
        start_idx = 0
        
        while start_idx < n_samples:
            end_idx = min(start_idx + window_size, n_samples)
            X_window = X_sorted[start_idx:end_idx]
            y_window = y_sorted[start_idx:end_idx]
            ts_window = timestamps_sorted[start_idx:end_idx]
            
            partitions.append((
                (ts_window[0], ts_window[-1]),
                X_window, y_window, ts_window
            ))
            start_idx += window_size
            if end_idx >= n_samples:
                break
        
        return partitions
    
    def _apply_multiple_testing_correction(
        self,
        p_values: np.ndarray
    ) -> np.ndarray:
        """Apply FDR or Bonferroni correction."""
        if self.correction == 'none':
            return p_values.copy()
        
        flat_p = p_values.ravel()
        _, adjusted_flat, _, _ = multipletests(
            flat_p, alpha=self.alpha, method=self.correction
        )
        return adjusted_flat.reshape(p_values.shape)
    
    def temporal_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        window_size: int = 100
    ) -> TemporalShiftResult:
        """
        Detect importance shifts across time windows.
        
        Partitions data, computes bootstrap importance per window,
        and tests for drift between consecutive windows.
        """
        # Implementation partitions data, computes importance per window,
        # performs pairwise drift tests, and applies multiple testing correction
        pass  # Full implementation in statfi/shift/detector.py
    
    def group_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray
    ) -> GroupShiftResult:
        """
        Detect importance differences across subpopulations.
        
        Computes importance per group and performs pairwise tests.
        """
        # Implementation computes importance per group, performs pairwise
        # statistical tests, computes effect sizes, and omnibus test if >2 groups
        pass  # Full implementation in statfi/shift/detector.py


# =============================================================================
# BOOTSTRAP ESTIMATOR
# =============================================================================

class BootstrapEstimator:
    """
    Bootstrap-based feature importance estimation.
    
    Computes feature importance using bootstrap resampling to quantify
    uncertainty and provide confidence intervals.
    """
    
    def __init__(
        self,
        n_bootstrap: int = 1000,
        method: str = 'nonparametric',
        confidence_level: float = 0.95,
        ci_method: str = 'percentile',
        n_jobs: int = -1,
        random_state: Optional[int] = None,
        verbose: bool = True
    ):
        self.n_bootstrap = n_bootstrap
        self.method = method
        self.confidence_level = confidence_level
        self.ci_method = ci_method
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        
        # Attributes set during fitting
        self.bootstrap_samples_ = None
        self.mean_importance_ = None
        self.std_importance_ = None
        self.ci_lower_ = None
        self.ci_upper_ = None
        self.feature_names_ = None
        self.n_features_ = None
        self.is_fitted_ = False
    
    def fit(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        importance_method: str = 'shap',
        model_params: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None
    ) -> 'BootstrapEstimator':
        """
        Compute bootstrap feature importance.
        
        1. Generate B bootstrap samples
        2. Train model on each sample
        3. Compute importance using chosen method
        4. Aggregate to get mean, std, and confidence intervals
        """
        self.feature_names_ = feature_names
        self.n_features_ = X.shape[1]
        
        if model_params is None:
            model_params = {}
        
        # Run bootstrap iterations
        bootstrap_results = []
        for b in range(self.n_bootstrap):
            # Generate bootstrap sample
            X_boot, y_boot = self._generate_bootstrap_sample(X, y)
            
            # Train model
            model = model_class(**model_params)
            model.fit(X_boot, y_boot)
            
            # Compute importance
            importance = self._compute_importance(model, X_boot, y_boot, importance_method)
            bootstrap_results.append(importance)
        
        self.bootstrap_samples_ = np.array(bootstrap_results)
        self._compute_statistics()
        self.is_fitted_ = True
        
        return self
    
    def _generate_bootstrap_sample(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a bootstrap sample."""
        n_samples = X.shape[0]
        
        if self.method == 'nonparametric':
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            return X[indices], y[indices]
        
        elif self.method == 'stratified':
            # Preserve class proportions
            unique_classes = np.unique(y)
            indices = []
            for cls in unique_classes:
                cls_indices = np.where(y == cls)[0]
                boot_indices = np.random.choice(cls_indices, size=len(cls_indices), replace=True)
                indices.extend(boot_indices)
            indices = np.array(indices)
            np.random.shuffle(indices)
            return X[indices], y[indices]
    
    def _compute_importance(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        method: str
    ) -> np.ndarray:
        """Compute feature importance for a single bootstrap sample."""
        # Delegates to ImportanceComputer which supports SHAP, LIME, permutation
        pass  # Full implementation in statfi/core/importance.py
    
    def _compute_statistics(self) -> None:
        """Compute mean, std, and confidence intervals."""
        self.mean_importance_ = np.mean(self.bootstrap_samples_, axis=0)
        self.std_importance_ = np.std(self.bootstrap_samples_, axis=0, ddof=1)
        
        # Percentile confidence intervals
        alpha = 1 - self.confidence_level
        self.ci_lower_ = np.percentile(self.bootstrap_samples_, (alpha/2)*100, axis=0)
        self.ci_upper_ = np.percentile(self.bootstrap_samples_, (1-alpha/2)*100, axis=0)
    
    def get_confidence_intervals(
        self,
        confidence_level: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get confidence intervals for all features."""
        if confidence_level is None:
            return self.ci_lower_, self.ci_upper_
        
        alpha = 1 - confidence_level
        ci_lower = np.percentile(self.bootstrap_samples_, (alpha/2)*100, axis=0)
        ci_upper = np.percentile(self.bootstrap_samples_, (1-alpha/2)*100, axis=0)
        return ci_lower, ci_upper


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    """
    Example usage of StatFI framework.
    
    Run with: python source_code_reference.py
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples, n_features = 200, 5
    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + 0.5 * X[:, 2] > 0).astype(int)
    
    print("StatFI Framework Demo")
    print("=" * 50)
    print(f"Dataset: {n_samples} samples, {n_features} features")
    print(f"True important features: feature_0, feature_2")
    print()
    
    # Note: This is a simplified reference. For full functionality,
    # use the actual statfi package:
    #
    # from statfi.consensus import ConsensusAggregator
    # aggregator = ConsensusAggregator(n_bootstrap=100, random_state=42)
    # aggregator.fit([RandomForestClassifier, LogisticRegression], X, y)
    # result = aggregator.consensus_importance()
    # print(result.summary())
    
    print("See docs/research_paper.md for full methodology and results.")
    print("See examples/notebooks/demo_consensus.ipynb for interactive demo.")
