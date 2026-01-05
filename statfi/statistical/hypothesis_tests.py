"""Hypothesis testing for feature importance."""

import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, Tuple
import warnings

from ..utils.validators import validate_alpha
from ..utils.logging import get_logger


logger = get_logger(__name__)


class HypothesisTest:
    """
    Base class for hypothesis tests.
    
    Parameters
    ----------
    alpha : float, default=0.05
        Significance level
    alternative : str, default='two-sided'
        Alternative hypothesis: 'two-sided', 'greater', 'less'
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        alternative: str = 'two-sided'
    ):
        validate_alpha(alpha)
        
        if alternative not in ['two-sided', 'greater', 'less']:
            raise ValueError(
                f"alternative must be 'two-sided', 'greater', or 'less', "
                f"got '{alternative}'"
            )
        
        self.alpha = alpha
        self.alternative = alternative
    
    def test(self, *args, **kwargs) -> Dict[str, Any]:
        """Run the test."""
        raise NotImplementedError
    
    def interpret(self, result: Dict[str, Any]) -> str:
        """
        Provide human-readable interpretation.
        
        Parameters
        ----------
        result : dict
            Test results
            
        Returns
        -------
        interpretation : str
            Human-readable interpretation
        """
        p_value = result['p_value']
        significant = result['significant']
        
        if significant:
            interpretation = (
                f"Result is statistically significant (p={p_value:.4f} < {self.alpha}). "
                f"We reject the null hypothesis at α={self.alpha}."
            )
        else:
            interpretation = (
                f"Result is not statistically significant (p={p_value:.4f} >= {self.alpha}). "
                f"We fail to reject the null hypothesis at α={self.alpha}."
            )
        
        if 'effect_size' in result and result['effect_size'] is not None:
            effect_size = result['effect_size']
            effect_interpretation = self._interpret_effect_size(effect_size)
            interpretation += f" Effect size: {effect_size:.3f} ({effect_interpretation})."
        
        return interpretation
    
    @staticmethod
    def _interpret_effect_size(effect_size: float) -> str:
        """Interpret effect size magnitude (Cohen's conventions)."""
        abs_effect = abs(effect_size)
        
        if abs_effect < 0.2:
            return "negligible"
        elif abs_effect < 0.5:
            return "small"
        elif abs_effect < 0.8:
            return "medium"
        else:
            return "large"


class OneSampleTTest(HypothesisTest):
    """
    One-sample t-test for feature significance.
    
    Tests H0: mean_importance = null_value (default 0)
    
    Parameters
    ----------
    alpha : float, default=0.05
        Significance level
    alternative : str, default='two-sided'
        Alternative hypothesis
        
    Examples
    --------
    >>> test = OneSampleTTest(alpha=0.05)
    >>> result = test.test(bootstrap_samples, feature_idx=0)
    >>> print(result['interpretation'])
    """
    
    def test(
        self,
        bootstrap_samples: np.ndarray,
        feature_idx: int,
        null_value: float = 0.0
    ) -> Dict[str, Any]:
        """
        Run one-sample t-test.
        
        Parameters
        ----------
        bootstrap_samples : ndarray, shape (n_bootstrap, n_features)
            Bootstrap importance samples
        feature_idx : int
            Index of feature to test
        null_value : float, default=0.0
            Null hypothesis value
            
        Returns
        -------
        result : dict
            Contains:
            - statistic: t-statistic
            - p_value: p-value
            - confidence_interval: CI for mean
            - effect_size: Cohen's d
            - significant: whether result is significant
            - interpretation: text interpretation
        """
        sample = bootstrap_samples[:, feature_idx]
        
        # t-test
        statistic, p_value = stats.ttest_1samp(
            sample,
            null_value,
            alternative=self.alternative
        )
        
        # Confidence interval
        mean = np.mean(sample)
        se = stats.sem(sample)
        ci = stats.t.interval(
            1 - self.alpha,
            len(sample) - 1,
            loc=mean,
            scale=se
        )
        
        # Effect size (Cohen's d)
        effect_size = (mean - null_value) / np.std(sample, ddof=1)
        
        # Significance
        significant = p_value < self.alpha
        
        result = {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'confidence_interval': (float(ci[0]), float(ci[1])),
            'mean': float(mean),
            'std': float(np.std(sample, ddof=1)),
            'effect_size': float(effect_size),
            'significant': bool(significant),
            'null_value': float(null_value),
            'alternative': self.alternative,
            'alpha': self.alpha
        }
        
        result['interpretation'] = self.interpret(result)
        
        return result


class PairedTTest(HypothesisTest):
    """
    Paired t-test for comparing two features.
    
    Tests H0: importance[i] = importance[j]
    
    Parameters
    ----------
    alpha : float, default=0.05
        Significance level
    alternative : str, default='two-sided'
        Alternative hypothesis
        
    Examples
    --------
    >>> test = PairedTTest(alpha=0.05)
    >>> result = test.test(bootstrap_samples, feature_i=0, feature_j=1)
    >>> print(f"Features differ: {result['significant']}")
    """
    
    def test(
        self,
        bootstrap_samples: np.ndarray,
        feature_i: int,
        feature_j: int
    ) -> Dict[str, Any]:
        """
        Run paired t-test.
        
        Parameters
        ----------
        bootstrap_samples : ndarray, shape (n_bootstrap, n_features)
            Bootstrap importance samples
        feature_i : int
            Index of first feature
        feature_j : int
            Index of second feature
            
        Returns
        -------
        result : dict
            Test results with interpretation
        """
        sample_i = bootstrap_samples[:, feature_i]
        sample_j = bootstrap_samples[:, feature_j]
        
        # Paired t-test
        statistic, p_value = stats.ttest_rel(
            sample_i,
            sample_j,
            alternative=self.alternative
        )
        
        # Difference
        diff = sample_i - sample_j
        mean_diff = np.mean(diff)
        se_diff = stats.sem(diff)
        
        # Confidence interval for difference
        ci = stats.t.interval(
            1 - self.alpha,
            len(diff) - 1,
            loc=mean_diff,
            scale=se_diff
        )
        
        # Effect size
        effect_size = mean_diff / np.std(diff, ddof=1)
        
        # Significance
        significant = p_value < self.alpha
        
        result = {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'confidence_interval': (float(ci[0]), float(ci[1])),
            'mean_difference': float(mean_diff),
            'std_difference': float(np.std(diff, ddof=1)),
            'mean_i': float(np.mean(sample_i)),
            'mean_j': float(np.mean(sample_j)),
            'effect_size': float(effect_size),
            'significant': bool(significant),
            'alternative': self.alternative,
            'alpha': self.alpha
        }
        
        result['interpretation'] = self.interpret(result)
        
        return result


class FTest(HypothesisTest):
    """
    F-test for variance comparison and model testing.
    
    Parameters
    ----------
    alpha : float, default=0.05
        Significance level
    """
    
    def __init__(self, alpha: float = 0.05):
        super().__init__(alpha=alpha, alternative='two-sided')
    
    def test_variance(
        self,
        sample1: np.ndarray,
        sample2: np.ndarray
    ) -> Dict[str, Any]:
        """
        Test equality of variances.
        
        Tests H0: var(sample1) = var(sample2)
        
        Parameters
        ----------
        sample1 : ndarray
            First sample
        sample2 : ndarray
            Second sample
            
        Returns
        -------
        result : dict
            Test results
        """
        var1 = np.var(sample1, ddof=1)
        var2 = np.var(sample2, ddof=1)
        
        # F-statistic
        if var1 >= var2:
            statistic = var1 / var2
            df1 = len(sample1) - 1
            df2 = len(sample2) - 1
        else:
            statistic = var2 / var1
            df1 = len(sample2) - 1
            df2 = len(sample1) - 1
        
        # p-value (two-tailed)
        p_value = 2 * min(
            stats.f.cdf(statistic, df1, df2),
            1 - stats.f.cdf(statistic, df1, df2)
        )
        
        significant = p_value < self.alpha
        
        result = {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'df1': int(df1),
            'df2': int(df2),
            'var1': float(var1),
            'var2': float(var2),
            'significant': bool(significant),
            'alpha': self.alpha
        }
        
        if significant:
            result['interpretation'] = (
                f"Variances are significantly different (p={p_value:.4f} < {self.alpha}). "
                f"Variance 1: {var1:.4f}, Variance 2: {var2:.4f}"
            )
        else:
            result['interpretation'] = (
                f"Variances are not significantly different (p={p_value:.4f} >= {self.alpha})."
            )
        
        return result
    
    def test_nested_models(
        self,
        rss_full: float,
        rss_reduced: float,
        df_full: int,
        df_reduced: int,
        n_samples: int
    ) -> Dict[str, Any]:
        """
        Test nested regression models.
        
        Tests whether full model provides significantly better fit than reduced model.
        
        Parameters
        ----------
        rss_full : float
            Residual sum of squares for full model
        rss_reduced : float
            Residual sum of squares for reduced model
        df_full : int
            Degrees of freedom for full model
        df_reduced : int
            Degrees of freedom for reduced model
        n_samples : int
            Number of samples
            
        Returns
        -------
        result : dict
            Test results
        """
        # F-statistic
        numerator = (rss_reduced - rss_full) / (df_reduced - df_full)
        denominator = rss_full / (n_samples - df_full)
        statistic = numerator / denominator
        
        # p-value
        df1 = df_reduced - df_full
        df2 = n_samples - df_full
        p_value = 1 - stats.f.cdf(statistic, df1, df2)
        
        significant = p_value < self.alpha
        
        result = {
            'statistic': float(statistic),
            'p_value': float(p_value),
            'df1': int(df1),
            'df2': int(df2),
            'rss_full': float(rss_full),
            'rss_reduced': float(rss_reduced),
            'significant': bool(significant),
            'alpha': self.alpha
        }
        
        if significant:
            result['interpretation'] = (
                f"Full model provides significantly better fit (p={p_value:.4f} < {self.alpha})."
            )
        else:
            result['interpretation'] = (
                f"Full model does not provide significantly better fit (p={p_value:.4f} >= {self.alpha}). "
                f"Reduced model is preferred."
            )
        
        return result


def test_feature_significance(
    bootstrap_estimator: Any,
    feature_idx: int,
    alpha: float = 0.05,
    null_value: float = 0.0,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Convenience function for testing feature significance.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_idx : int
        Index of feature to test
    alpha : float, default=0.05
        Significance level
    null_value : float, default=0.0
        Null hypothesis value
    alternative : str, default='two-sided'
        Alternative hypothesis
        
    Returns
    -------
    result : dict
        Test results with interpretation
    """
    test = OneSampleTTest(alpha=alpha, alternative=alternative)
    result = test.test(
        bootstrap_estimator.bootstrap_samples_,
        feature_idx,
        null_value=null_value
    )
    
    # Add feature name
    result['feature_name'] = bootstrap_estimator.feature_names_[feature_idx]
    
    return result


def compare_features(
    bootstrap_estimator: Any,
    feature_i: int,
    feature_j: int,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Compare two features statistically.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_i : int
        Index of first feature
    feature_j : int
        Index of second feature
    alpha : float, default=0.05
        Significance level
    alternative : str, default='two-sided'
        Alternative hypothesis
        
    Returns
    -------
    result : dict
        Test results with interpretation
    """
    test = PairedTTest(alpha=alpha, alternative=alternative)
    result = test.test(
        bootstrap_estimator.bootstrap_samples_,
        feature_i,
        feature_j
    )
    
    # Add feature names
    result['feature_i_name'] = bootstrap_estimator.feature_names_[feature_i]
    result['feature_j_name'] = bootstrap_estimator.feature_names_[feature_j]
    
    return result


def compute_effect_size(
    sample1: np.ndarray,
    sample2: Optional[np.ndarray] = None,
    method: str = 'cohens_d'
) -> float:
    """
    Compute effect size.
    
    Parameters
    ----------
    sample1 : ndarray
        First sample (or differences if sample2 is None)
    sample2 : ndarray, optional
        Second sample for comparison
    method : str, default='cohens_d'
        Effect size measure: 'cohens_d', 'hedges_g', 'glass_delta'
        
    Returns
    -------
    effect_size : float
        Effect size value
    """
    if sample2 is None:
        # One-sample case
        mean = np.mean(sample1)
        std = np.std(sample1, ddof=1)
        return mean / std
    
    # Two-sample case
    mean1 = np.mean(sample1)
    mean2 = np.mean(sample2)
    
    if method == 'cohens_d':
        # Pooled standard deviation
        n1 = len(sample1)
        n2 = len(sample2)
        var1 = np.var(sample1, ddof=1)
        var2 = np.var(sample2, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return (mean1 - mean2) / pooled_std
    
    elif method == 'hedges_g':
        # Hedges' g (corrected Cohen's d for small samples)
        cohens_d = compute_effect_size(sample1, sample2, method='cohens_d')
        n = len(sample1) + len(sample2)
        correction = 1 - (3 / (4 * n - 9))
        return cohens_d * correction
    
    elif method == 'glass_delta':
        # Glass's delta (using control group std)
        std2 = np.std(sample2, ddof=1)
        return (mean1 - mean2) / std2
    
    else:
        raise ValueError(f"Unknown method: {method}")


def multiple_testing_correction(
    p_values: np.ndarray,
    method: str = 'bonferroni',
    alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply multiple testing correction.
    
    Parameters
    ----------
    p_values : ndarray
        Array of p-values
    method : str, default='bonferroni'
        Correction method: 'bonferroni', 'holm', 'fdr_bh', 'fdr_by'
    alpha : float, default=0.05
        Family-wise error rate
        
    Returns
    -------
    rejected : ndarray of bool
        Array indicating which hypotheses are rejected
    adjusted_p_values : ndarray
        Adjusted p-values
    """
    from statsmodels.stats.multitest import multipletests
    
    rejected, adjusted_p_values, _, _ = multipletests(
        p_values,
        alpha=alpha,
        method=method
    )
    
    return rejected, adjusted_p_values
