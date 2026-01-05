"""
Shift Detection for Feature Importance.

This module provides the ShiftDetector class for detecting temporal and
distributional shifts in feature importance across time windows or subpopulations.
"""

from typing import Optional, Union, Dict, List, Tuple, Any
from datetime import datetime
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ..utils.logging import get_logger
from ..utils.validators import validate_input_data
from .results import TemporalShiftResult, GroupShiftResult


logger = get_logger(__name__)


class ShiftDetector:
    """
    Detect temporal and distributional shifts in feature importance.
    
    This class provides methods to detect when feature importance changes
    significantly over time or across subpopulations.
    
    Parameters
    ----------
    test_method : str, default='ks'
        Statistical test for comparing distributions:
        - 'ks': Kolmogorov-Smirnov test (non-parametric)
        - 'permutation': Permutation test for mean differences
        - 'mmd': Maximum Mean Discrepancy (kernel-based)
    alpha : float, default=0.05
        Significance level for drift detection
    correction : str, default='fdr_bh'
        Multiple testing correction method:
        - 'fdr_bh': Benjamini-Hochberg FDR
        - 'bonferroni': Bonferroni correction
        - 'holm': Holm-Bonferroni
        - 'none': No correction
    n_bootstrap : int, default=500
        Number of bootstrap samples per window/group
    n_jobs : int, default=-1
        Number of parallel jobs (-1 uses all CPUs)
    random_state : int, optional
        Random seed for reproducibility
        
    Attributes
    ----------
    is_fitted_ : bool
        Whether the detector has been fitted
        
    Examples
    --------
    >>> from statfi.shift import ShiftDetector
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> 
    >>> detector = ShiftDetector(alpha=0.05, n_bootstrap=100)
    >>> result = detector.temporal_shift(
    ...     RandomForestClassifier, X, y, timestamps,
    ...     window_size=30
    ... )
    >>> print(result.summary())
    """
    
    # Valid test methods
    VALID_TEST_METHODS = {'ks', 'permutation', 'mmd'}
    
    # Valid correction methods
    VALID_CORRECTIONS = {'fdr_bh', 'bonferroni', 'holm', 'none'}
    
    def __init__(
        self,
        test_method: str = 'ks',
        alpha: float = 0.05,
        correction: str = 'fdr_bh',
        n_bootstrap: int = 500,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ):
        # Validate test_method
        if test_method not in self.VALID_TEST_METHODS:
            raise ValueError(
                f"test_method must be one of {self.VALID_TEST_METHODS}, "
                f"got '{test_method}'"
            )
        
        # Validate alpha
        if not 0 < alpha < 1:
            raise ValueError(
                f"alpha must be between 0 and 1 (exclusive), got {alpha}"
            )
        
        # Validate correction
        if correction not in self.VALID_CORRECTIONS:
            raise ValueError(
                f"correction must be one of {self.VALID_CORRECTIONS}, "
                f"got '{correction}'"
            )
        
        # Validate n_bootstrap
        if n_bootstrap < 10:
            raise ValueError(
                f"n_bootstrap must be at least 10, got {n_bootstrap}"
            )
        
        self.test_method = test_method
        self.alpha = alpha
        self.correction = correction
        self.n_bootstrap = n_bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        
        # Set random state
        if random_state is not None:
            np.random.seed(random_state)
        
        # Attributes set during fitting
        self.is_fitted_ = False
        self.feature_names_ = None
        self.n_features_ = None
        
        logger.debug(
            f"ShiftDetector initialized with test_method='{test_method}', "
            f"alpha={alpha}, correction='{correction}', n_bootstrap={n_bootstrap}"
        )
    
    def drift_score(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute drift score between two importance distributions.
        
        Uses the configured test method to compute a drift score
        (test statistic) and p-value.
        
        Parameters
        ----------
        dist1 : np.ndarray
            First importance distribution (bootstrap samples)
        dist2 : np.ndarray
            Second importance distribution (bootstrap samples)
            
        Returns
        -------
        score : float
            Drift magnitude (test statistic)
        p_value : float
            Statistical significance
            
        Notes
        -----
        The drift score is symmetric: drift_score(A, B) == drift_score(B, A)
        """
        dist1 = np.asarray(dist1).ravel()
        dist2 = np.asarray(dist2).ravel()
        
        if len(dist1) == 0 or len(dist2) == 0:
            raise ValueError("Distributions cannot be empty")
        
        if self.test_method == 'ks':
            # Kolmogorov-Smirnov test
            statistic, p_value = stats.ks_2samp(dist1, dist2)
            return float(statistic), float(p_value)
        
        elif self.test_method == 'permutation':
            # Permutation test for mean difference
            return self._permutation_test(dist1, dist2)
        
        elif self.test_method == 'mmd':
            # Maximum Mean Discrepancy
            return self._mmd_test(dist1, dist2)
        
        else:
            raise ValueError(f"Unknown test method: {self.test_method}")
    
    def _permutation_test(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray,
        n_permutations: int = 1000
    ) -> Tuple[float, float]:
        """Permutation test for mean difference."""
        observed_diff = abs(np.mean(dist1) - np.mean(dist2))
        
        # Combine distributions
        combined = np.concatenate([dist1, dist2])
        n1 = len(dist1)
        
        # Generate permutation distribution
        count = 0
        rng = np.random.RandomState(self.random_state)
        
        for _ in range(n_permutations):
            rng.shuffle(combined)
            perm_diff = abs(np.mean(combined[:n1]) - np.mean(combined[n1:]))
            if perm_diff >= observed_diff:
                count += 1
        
        p_value = (count + 1) / (n_permutations + 1)
        
        return float(observed_diff), float(p_value)
    
    def _mmd_test(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray,
        n_permutations: int = 1000
    ) -> Tuple[float, float]:
        """Maximum Mean Discrepancy test with RBF kernel."""
        # Compute MMD^2 statistic
        def rbf_kernel(x, y, sigma=1.0):
            return np.exp(-np.square(x - y) / (2 * sigma ** 2))
        
        # Estimate bandwidth using median heuristic
        combined = np.concatenate([dist1, dist2])
        sigma = np.median(np.abs(combined - np.median(combined))) + 1e-10
        
        # Compute MMD^2
        n1, n2 = len(dist1), len(dist2)
        
        # K(X, X)
        xx = np.mean([rbf_kernel(dist1[i], dist1[j], sigma) 
                      for i in range(n1) for j in range(n1) if i != j])
        # K(Y, Y)
        yy = np.mean([rbf_kernel(dist2[i], dist2[j], sigma) 
                      for i in range(n2) for j in range(n2) if i != j])
        # K(X, Y)
        xy = np.mean([rbf_kernel(dist1[i], dist2[j], sigma) 
                      for i in range(n1) for j in range(n2)])
        
        mmd_squared = xx + yy - 2 * xy
        mmd = np.sqrt(max(0, mmd_squared))
        
        # Permutation test for p-value
        count = 0
        rng = np.random.RandomState(self.random_state)
        
        for _ in range(n_permutations):
            rng.shuffle(combined)
            perm_d1, perm_d2 = combined[:n1], combined[n1:]
            
            pxx = np.mean([rbf_kernel(perm_d1[i], perm_d1[j], sigma) 
                          for i in range(n1) for j in range(n1) if i != j])
            pyy = np.mean([rbf_kernel(perm_d2[i], perm_d2[j], sigma) 
                          for i in range(n2) for j in range(n2) if i != j])
            pxy = np.mean([rbf_kernel(perm_d1[i], perm_d2[j], sigma) 
                          for i in range(n1) for j in range(n2)])
            
            perm_mmd = np.sqrt(max(0, pxx + pyy - 2 * pxy))
            if perm_mmd >= mmd:
                count += 1
        
        p_value = (count + 1) / (n_permutations + 1)
        
        return float(mmd), float(p_value)

    def _partition_by_time(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        window_size: Union[int, str] = 'auto',
        step_size: Optional[int] = None
    ) -> List[Tuple[Tuple[datetime, datetime], np.ndarray, np.ndarray, np.ndarray]]:
        """
        Partition data into time windows based on timestamps.
        
        Parameters
        ----------
        X : np.ndarray
            Feature matrix, shape (n_samples, n_features)
        y : np.ndarray
            Target array, shape (n_samples,)
        timestamps : np.ndarray
            Timestamp array, shape (n_samples,)
        window_size : int or str, default='auto'
            Number of samples per window, or 'auto' to determine automatically
        step_size : int, optional
            Step size between windows. If None, uses window_size (non-overlapping)
            
        Returns
        -------
        partitions : List[Tuple[Tuple[datetime, datetime], np.ndarray, np.ndarray, np.ndarray]]
            List of (window_bounds, X_window, y_window, timestamps_window) tuples
            
        Notes
        -----
        The union of all time windows covers all data points.
        Windows are non-overlapping when step_size equals window_size.
        """
        n_samples = len(timestamps)
        
        # Convert timestamps to numpy array if needed
        timestamps = np.asarray(timestamps)
        
        # Sort by timestamp
        sort_idx = np.argsort(timestamps)
        X_sorted = X[sort_idx]
        y_sorted = y[sort_idx]
        timestamps_sorted = timestamps[sort_idx]
        
        # Determine window size
        if window_size == 'auto':
            # Aim for ~5-10 windows
            window_size = max(n_samples // 7, 20)
        
        if window_size < 10:
            raise ValueError(
                f"window_size must be at least 10, got {window_size}"
            )
        
        if window_size > n_samples:
            raise ValueError(
                f"window_size ({window_size}) cannot exceed number of samples ({n_samples})"
            )
        
        # Determine step size
        if step_size is None:
            step_size = window_size  # Non-overlapping by default
        
        if step_size < 1:
            raise ValueError(f"step_size must be at least 1, got {step_size}")
        
        partitions = []
        start_idx = 0
        
        while start_idx < n_samples:
            end_idx = min(start_idx + window_size, n_samples)
            
            # Extract window data
            X_window = X_sorted[start_idx:end_idx]
            y_window = y_sorted[start_idx:end_idx]
            ts_window = timestamps_sorted[start_idx:end_idx]
            
            # Get window bounds
            window_start = ts_window[0]
            window_end = ts_window[-1]
            
            # Convert to datetime if needed
            if not isinstance(window_start, datetime):
                try:
                    window_start = datetime.fromtimestamp(float(window_start))
                    window_end = datetime.fromtimestamp(float(window_end))
                except (ValueError, TypeError, OSError):
                    # Keep as-is if conversion fails
                    pass
            
            partitions.append((
                (window_start, window_end),
                X_window,
                y_window,
                ts_window
            ))
            
            # Move to next window
            start_idx += step_size
            
            # If we've covered all data, stop
            if end_idx >= n_samples:
                break
        
        logger.debug(f"Created {len(partitions)} time windows")
        
        return partitions
    
    def _apply_multiple_testing_correction(
        self,
        p_values: np.ndarray
    ) -> np.ndarray:
        """
        Apply multiple testing correction to p-values.
        
        Parameters
        ----------
        p_values : np.ndarray
            Raw p-values, shape (n_comparisons, n_features)
            
        Returns
        -------
        adjusted_p_values : np.ndarray
            Corrected p-values, same shape as input
        """
        if self.correction == 'none':
            return p_values.copy()
        
        original_shape = p_values.shape
        flat_p = p_values.ravel()
        
        # Apply correction
        _, adjusted_flat, _, _ = multipletests(
            flat_p,
            alpha=self.alpha,
            method=self.correction
        )
        
        return adjusted_flat.reshape(original_shape)

    def _compute_effect_size(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Compute Cohen's d effect size and confidence interval.
        
        Parameters
        ----------
        dist1 : np.ndarray
            First importance distribution (bootstrap samples)
        dist2 : np.ndarray
            Second importance distribution (bootstrap samples)
            
        Returns
        -------
        effect_size : float
            Cohen's d effect size
        ci_lower : float
            Lower bound of 95% CI for effect size
        ci_upper : float
            Upper bound of 95% CI for effect size
        """
        n1, n2 = len(dist1), len(dist2)
        mean1, mean2 = np.mean(dist1), np.mean(dist2)
        var1, var2 = np.var(dist1, ddof=1), np.var(dist2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Cohen's d
        if pooled_std < 1e-10:
            effect_size = 0.0
        else:
            effect_size = (mean1 - mean2) / pooled_std
        
        # Standard error of Cohen's d (approximation)
        se = np.sqrt((n1 + n2) / (n1 * n2) + effect_size**2 / (2 * (n1 + n2)))
        
        # 95% CI
        z = 1.96
        ci_lower = effect_size - z * se
        ci_upper = effect_size + z * se
        
        return float(effect_size), float(ci_lower), float(ci_upper)

    def _omnibus_test(
        self,
        group_samples: Dict[str, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Perform Kruskal-Wallis H-test (non-parametric ANOVA).
        
        Parameters
        ----------
        group_samples : Dict[str, np.ndarray]
            Mapping of group name to bootstrap samples for a single feature
            
        Returns
        -------
        result : Dict[str, Any]
            Dictionary with 'statistic' and 'p_value'
        """
        # Extract samples as list of arrays
        samples_list = list(group_samples.values())
        
        # Kruskal-Wallis H-test (non-parametric)
        statistic, p_value = stats.kruskal(*samples_list)
        
        return {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'test_name': 'Kruskal-Wallis H-test'
        }

    def group_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        model_params: Optional[Dict] = None,
        importance_method: str = 'shap',
        feature_names: Optional[List[str]] = None
    ) -> GroupShiftResult:
        """
        Detect importance differences across subpopulations.
        
        Computes bootstrap importance for each group and performs
        pairwise statistical tests to identify features with
        significantly different importance across groups.
        
        Parameters
        ----------
        model_class : type
            Model class to instantiate and train
        X : np.ndarray
            Feature matrix, shape (n_samples, n_features)
        y : np.ndarray
            Target array, shape (n_samples,)
        groups : np.ndarray
            Group labels, shape (n_samples,)
        model_params : dict, optional
            Parameters for model initialization
        importance_method : str, default='shap'
            Method for computing importance
        feature_names : list, optional
            Feature names
            
        Returns
        -------
        result : GroupShiftResult
            Contains per-group importance, pairwise comparisons,
            effect sizes, and flagged features.
        """
        from ..core.bootstrap import BootstrapEstimator
        from itertools import combinations
        
        logger.info("Starting group shift detection")
        
        # Validate inputs
        X = np.asarray(X)
        y = np.asarray(y)
        groups = np.asarray(groups)
        
        if len(X) != len(y) or len(X) != len(groups):
            raise ValueError(
                f"X, y, and groups must have same length. "
                f"Got X: {len(X)}, y: {len(y)}, groups: {len(groups)}"
            )
        
        # Get unique groups
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)
        
        if n_groups < 2:
            raise ValueError(
                f"Need at least 2 groups for comparison, got {n_groups}"
            )
        
        # Convert group labels to strings for consistent handling
        group_names = [str(g) for g in unique_groups]
        
        if model_params is None:
            model_params = {}
        
        n_features = X.shape[1]
        self.n_features_ = n_features
        self.feature_names_ = feature_names or [f"feature_{i}" for i in range(n_features)]
        
        logger.info(f"Computing importance for {n_groups} groups: {group_names}")
        
        # Compute bootstrap importance for each group
        importance_per_group = {}
        ci_per_group = {}
        bootstrap_samples_per_group = {}
        
        for g_idx, (group_val, group_name) in enumerate(zip(unique_groups, group_names)):
            # Get data for this group
            mask = groups == group_val
            X_group = X[mask]
            y_group = y[mask]
            
            if len(X_group) < 10:
                raise ValueError(
                    f"Group '{group_name}' has only {len(X_group)} samples. "
                    "Need at least 10 samples per group."
                )
            
            logger.debug(f"Processing group '{group_name}' ({len(X_group)} samples)")
            
            # Create bootstrap estimator for this group
            boot = BootstrapEstimator(
                n_bootstrap=self.n_bootstrap,
                n_jobs=self.n_jobs,
                random_state=self.random_state + g_idx if self.random_state else None,
                verbose=False
            )
            
            # Fit and compute importance
            boot.fit(
                model_class,
                X_group,
                y_group,
                importance_method=importance_method,
                model_params=model_params,
                feature_names=self.feature_names_
            )
            
            # Store results
            importance_per_group[group_name] = boot.mean_importance_
            ci_per_group[group_name] = np.column_stack([boot.ci_lower_, boot.ci_upper_])
            bootstrap_samples_per_group[group_name] = boot.bootstrap_samples_
        
        # Perform pairwise statistical tests
        logger.info("Performing pairwise statistical tests")
        
        group_pairs = list(combinations(group_names, 2))
        n_pairs = len(group_pairs)
        
        pairwise_tests = {}
        effect_sizes = {}
        all_p_values = []  # For multiple testing correction
        
        for g1, g2 in group_pairs:
            samples1 = bootstrap_samples_per_group[g1]
            samples2 = bootstrap_samples_per_group[g2]
            
            pair_results = {
                'statistic': np.zeros(n_features),
                'p_value': np.zeros(n_features),
                'adjusted_p_value': np.zeros(n_features)  # Will be filled later
            }
            pair_effect_sizes = np.zeros((n_features, 3))  # effect, ci_lower, ci_upper
            
            for f_idx in range(n_features):
                dist1 = samples1[:, f_idx]
                dist2 = samples2[:, f_idx]
                
                # Drift score (statistical test)
                score, p_val = self.drift_score(dist1, dist2)
                pair_results['statistic'][f_idx] = score
                pair_results['p_value'][f_idx] = p_val
                all_p_values.append(p_val)
                
                # Effect size
                effect, ci_low, ci_high = self._compute_effect_size(dist1, dist2)
                pair_effect_sizes[f_idx] = [effect, ci_low, ci_high]
            
            pairwise_tests[(g1, g2)] = pair_results
            effect_sizes[(g1, g2)] = pair_effect_sizes
        
        # Apply multiple testing correction across all pairwise comparisons
        if len(all_p_values) > 0:
            all_p_values = np.array(all_p_values)
            adjusted_p_values = self._apply_multiple_testing_correction(
                all_p_values.reshape(1, -1)
            ).ravel()
            
            # Distribute adjusted p-values back to pairwise tests
            idx = 0
            for g1, g2 in group_pairs:
                for f_idx in range(n_features):
                    pairwise_tests[(g1, g2)]['adjusted_p_value'][f_idx] = adjusted_p_values[idx]
                    idx += 1
        
        # Perform omnibus test if >2 groups
        omnibus_test = None
        if n_groups > 2:
            logger.info("Performing omnibus test (Kruskal-Wallis)")
            
            # Aggregate omnibus test across features
            omnibus_statistics = []
            omnibus_p_values = []
            
            for f_idx in range(n_features):
                group_samples = {
                    g: bootstrap_samples_per_group[g][:, f_idx]
                    for g in group_names
                }
                result = self._omnibus_test(group_samples)
                omnibus_statistics.append(result['statistic'])
                omnibus_p_values.append(result['p_value'])
            
            # Report aggregate omnibus test (mean statistic, combined p-value)
            omnibus_test = {
                'statistic': float(np.mean(omnibus_statistics)),
                'p_value': float(np.median(omnibus_p_values)),
                'per_feature_statistics': np.array(omnibus_statistics),
                'per_feature_p_values': np.array(omnibus_p_values),
                'test_name': 'Kruskal-Wallis H-test'
            }
        
        # Flag features with significant differences
        significant_features = {}
        for f_idx, feat_name in enumerate(self.feature_names_):
            significant_pairs = []
            for g1, g2 in group_pairs:
                if pairwise_tests[(g1, g2)]['adjusted_p_value'][f_idx] < self.alpha:
                    significant_pairs.append((g1, g2))
            significant_features[feat_name] = significant_pairs
        
        self.is_fitted_ = True
        
        n_significant = len([f for f, pairs in significant_features.items() if len(pairs) > 0])
        logger.info(
            f"Group shift detection complete. "
            f"{n_significant}/{n_features} features with significant group differences"
        )
        
        return GroupShiftResult(
            groups=group_names,
            importance_per_group=importance_per_group,
            ci_per_group=ci_per_group,
            pairwise_tests=pairwise_tests,
            omnibus_test=omnibus_test,
            effect_sizes=effect_sizes,
            significant_features=significant_features,
            feature_names=self.feature_names_,
            alpha=self.alpha,
            correction_method=self.correction
        )

    def temporal_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        window_size: Union[int, str] = 'auto',
        step_size: Optional[int] = None,
        model_params: Optional[Dict] = None,
        importance_method: str = 'shap',
        feature_names: Optional[List[str]] = None
    ) -> TemporalShiftResult:
        """
        Detect importance shifts across time windows.
        
        Partitions data into time windows, computes bootstrap importance
        for each window, and tests for significant drift between consecutive
        windows.
        
        Parameters
        ----------
        model_class : type
            Model class to instantiate and train
        X : np.ndarray
            Feature matrix, shape (n_samples, n_features)
        y : np.ndarray
            Target array, shape (n_samples,)
        timestamps : np.ndarray
            Timestamp array, shape (n_samples,)
        window_size : int or str, default='auto'
            Number of samples per window
        step_size : int, optional
            Step size between windows
        model_params : dict, optional
            Parameters for model initialization
        importance_method : str, default='shap'
            Method for computing importance
        feature_names : list, optional
            Feature names
            
        Returns
        -------
        result : TemporalShiftResult
            Contains per-window importance, drift scores, p-values,
            and flagged features with significant drift.
        """
        from ..core.bootstrap import BootstrapEstimator
        
        logger.info("Starting temporal shift detection")
        
        # Validate inputs
        X = np.asarray(X)
        y = np.asarray(y)
        timestamps = np.asarray(timestamps)
        
        if len(X) != len(y) or len(X) != len(timestamps):
            raise ValueError(
                f"X, y, and timestamps must have same length. "
                f"Got X: {len(X)}, y: {len(y)}, timestamps: {len(timestamps)}"
            )
        
        if model_params is None:
            model_params = {}
        
        n_features = X.shape[1]
        self.n_features_ = n_features
        self.feature_names_ = feature_names or [f"feature_{i}" for i in range(n_features)]
        
        # Partition data into time windows
        partitions = self._partition_by_time(
            X, y, timestamps, window_size, step_size
        )
        
        n_windows = len(partitions)
        
        if n_windows < 2:
            raise ValueError(
                f"Need at least 2 time windows for drift detection, got {n_windows}. "
                "Try reducing window_size."
            )
        
        logger.info(f"Computing importance for {n_windows} time windows")
        
        # Compute bootstrap importance for each window
        window_bounds = []
        importance_per_window = np.zeros((n_windows, n_features))
        ci_per_window = np.zeros((n_windows, n_features, 2))
        bootstrap_samples_per_window = []
        
        for w_idx, (bounds, X_window, y_window, _) in enumerate(partitions):
            window_bounds.append(bounds)
            
            logger.debug(f"Processing window {w_idx + 1}/{n_windows}")
            
            # Create bootstrap estimator for this window
            boot = BootstrapEstimator(
                n_bootstrap=self.n_bootstrap,
                n_jobs=self.n_jobs,
                random_state=self.random_state + w_idx if self.random_state else None,
                verbose=False
            )
            
            # Fit and compute importance
            boot.fit(
                model_class,
                X_window,
                y_window,
                importance_method=importance_method,
                model_params=model_params,
                feature_names=self.feature_names_
            )
            
            # Store results
            importance_per_window[w_idx] = boot.mean_importance_
            ci_per_window[w_idx, :, 0] = boot.ci_lower_
            ci_per_window[w_idx, :, 1] = boot.ci_upper_
            bootstrap_samples_per_window.append(boot.bootstrap_samples_)
        
        # Compute drift scores between consecutive windows
        n_comparisons = n_windows - 1
        drift_scores = np.zeros((n_comparisons, n_features))
        p_values = np.zeros((n_comparisons, n_features))
        
        logger.info("Computing drift scores between consecutive windows")
        
        for c_idx in range(n_comparisons):
            samples_before = bootstrap_samples_per_window[c_idx]
            samples_after = bootstrap_samples_per_window[c_idx + 1]
            
            for f_idx in range(n_features):
                dist1 = samples_before[:, f_idx]
                dist2 = samples_after[:, f_idx]
                
                score, p_val = self.drift_score(dist1, dist2)
                drift_scores[c_idx, f_idx] = score
                p_values[c_idx, f_idx] = p_val
        
        # Apply multiple testing correction
        adjusted_p_values = self._apply_multiple_testing_correction(p_values)
        
        # Flag features with significant drift
        significant_drift = {}
        for f_idx, feat_name in enumerate(self.feature_names_):
            significant_windows = []
            for c_idx in range(n_comparisons):
                if adjusted_p_values[c_idx, f_idx] < self.alpha:
                    significant_windows.append(c_idx + 1)  # Window index after drift
            significant_drift[feat_name] = significant_windows
        
        self.is_fitted_ = True
        
        n_drifting = len([f for f, w in significant_drift.items() if len(w) > 0])
        logger.info(f"Temporal shift detection complete. {n_drifting}/{n_features} features with significant drift")
        
        return TemporalShiftResult(
            windows=window_bounds,
            importance_per_window=importance_per_window,
            ci_per_window=ci_per_window,
            drift_scores=drift_scores,
            p_values=p_values,
            adjusted_p_values=adjusted_p_values,
            significant_drift=significant_drift,
            feature_names=self.feature_names_,
            alpha=self.alpha,
            correction_method=self.correction
        )


    def save_result(
        self,
        result: Union[TemporalShiftResult, GroupShiftResult],
        filepath: str
    ) -> None:
        """
        Save shift detection result to disk.
        
        Parameters
        ----------
        result : TemporalShiftResult or GroupShiftResult
            Result object to save
        filepath : str
            Path to save file
        """
        import pickle
        from pathlib import Path
        
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True, parents=True)
        
        # Determine result type
        if isinstance(result, TemporalShiftResult):
            result_type = 'temporal'
        elif isinstance(result, GroupShiftResult):
            result_type = 'group'
        else:
            raise TypeError(
                f"result must be TemporalShiftResult or GroupShiftResult, "
                f"got {type(result)}"
            )
        
        # Serialize result
        data = {
            'result_type': result_type,
            'detector_config': {
                'test_method': self.test_method,
                'alpha': self.alpha,
                'correction': self.correction,
                'n_bootstrap': self.n_bootstrap,
                'random_state': self.random_state
            }
        }
        
        if result_type == 'temporal':
            data['result'] = {
                'windows': result.windows,
                'importance_per_window': result.importance_per_window,
                'ci_per_window': result.ci_per_window,
                'drift_scores': result.drift_scores,
                'p_values': result.p_values,
                'adjusted_p_values': result.adjusted_p_values,
                'significant_drift': result.significant_drift,
                'feature_names': result.feature_names,
                'alpha': result.alpha,
                'correction_method': result.correction_method
            }
        else:  # group
            # Convert tuple keys to string for serialization
            pairwise_tests_serializable = {
                f"{k[0]}|{k[1]}": v for k, v in result.pairwise_tests.items()
            }
            effect_sizes_serializable = {
                f"{k[0]}|{k[1]}": v for k, v in result.effect_sizes.items()
            }
            
            data['result'] = {
                'groups': result.groups,
                'importance_per_group': result.importance_per_group,
                'ci_per_group': result.ci_per_group,
                'pairwise_tests': pairwise_tests_serializable,
                'omnibus_test': result.omnibus_test,
                'effect_sizes': effect_sizes_serializable,
                'significant_features': result.significant_features,
                'feature_names': result.feature_names,
                'alpha': result.alpha,
                'correction_method': result.correction_method
            }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved {result_type} shift result to {filepath}")
    
    @classmethod
    def load_result(
        cls,
        filepath: str
    ) -> Union[TemporalShiftResult, GroupShiftResult]:
        """
        Load shift detection result from disk.
        
        Parameters
        ----------
        filepath : str
            Path to saved file
            
        Returns
        -------
        result : TemporalShiftResult or GroupShiftResult
            Loaded result object
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        result_type = data['result_type']
        result_data = data['result']
        
        if result_type == 'temporal':
            result = TemporalShiftResult(
                windows=result_data['windows'],
                importance_per_window=result_data['importance_per_window'],
                ci_per_window=result_data['ci_per_window'],
                drift_scores=result_data['drift_scores'],
                p_values=result_data['p_values'],
                adjusted_p_values=result_data['adjusted_p_values'],
                significant_drift=result_data['significant_drift'],
                feature_names=result_data['feature_names'],
                alpha=result_data['alpha'],
                correction_method=result_data['correction_method']
            )
        else:  # group
            # Convert string keys back to tuples
            pairwise_tests = {
                tuple(k.split('|')): v 
                for k, v in result_data['pairwise_tests'].items()
            }
            effect_sizes = {
                tuple(k.split('|')): v 
                for k, v in result_data['effect_sizes'].items()
            }
            
            result = GroupShiftResult(
                groups=result_data['groups'],
                importance_per_group=result_data['importance_per_group'],
                ci_per_group=result_data['ci_per_group'],
                pairwise_tests=pairwise_tests,
                omnibus_test=result_data['omnibus_test'],
                effect_sizes=effect_sizes,
                significant_features=result_data['significant_features'],
                feature_names=result_data['feature_names'],
                alpha=result_data['alpha'],
                correction_method=result_data['correction_method']
            )
        
        logger.info(f"Loaded {result_type} shift result from {filepath}")
        
        return result
