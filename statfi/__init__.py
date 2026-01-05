"""
StatFI: Statistical Feature Importance with Uncertainty Quantification

A comprehensive framework for computing and analyzing feature importance
with statistical uncertainty quantification using bootstrap resampling.
"""

__version__ = "0.1.0"

from .core import BootstrapEstimator, ImportanceComputer
from .statistical import (
    test_feature_significance,
    compare_features,
    ANOVAAnalysis,
    FeatureImportanceRegression,
    compute_feature_characteristics
)
from .visualization import (
    plot_importance_with_ci,
    plot_bootstrap_distributions,
    plot_anova_groups,
    plot_regression_diagnostics
)

import numpy as np
from typing import Optional, Union, Callable, Dict, Any, List
import warnings

from .utils.logging import setup_logger, get_logger


logger = get_logger(__name__)


class StatFI:
    """
    Main StatFI interface for statistical feature importance analysis.
    
    This is the primary class users will interact with.
    Provides high-level API for all functionality.
    
    Parameters
    ----------
    base_method : str, default='shap'
        Base importance method: 'shap', 'lime', 'permutation', 'integrated_gradients'
    n_bootstrap : int, default=1000
        Number of bootstrap samples
    confidence_level : float, default=0.95
        Confidence level for intervals
    n_jobs : int, default=-1
        Number of parallel jobs
    random_state : int, optional
        Random seed
    cache_results : bool, default=True
        Whether to cache results
    verbose : bool, default=True
        Verbosity level
        
    Attributes
    ----------
    bootstrap_estimator_ : BootstrapEstimator
        Fitted bootstrap estimator
    feature_names_ : list
        Feature names
    n_features_ : int
        Number of features
    is_fitted_ : bool
        Whether the estimator has been fitted
        
    Examples
    --------
    >>> from statfi import StatFI
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import make_classification
    >>> 
    >>> X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    >>> 
    >>> # Initialize StatFI
    >>> statfi = StatFI(base_method='shap', n_bootstrap=500)
    >>> 
    >>> # Fit
    >>> statfi.fit(RandomForestClassifier, X, y, 
    ...            model_params={'n_estimators': 100, 'random_state': 42})
    >>> 
    >>> # Get results
    >>> results = statfi.summary()
    >>> 
    >>> # Test feature significance
    >>> sig_test = statfi.test_feature_significance(feature_idx=0)
    >>> print(f"Feature 0 p-value: {sig_test['p_value']:.4f}")
    >>> 
    >>> # Compare features
    >>> comparison = statfi.compare_features(0, 1)
    >>> print(f"Feature 0 vs 1 p-value: {comparison['p_value']:.4f}")
    >>> 
    >>> # ANOVA
    >>> groups = {'group1': [0, 1, 2], 'group2': [3, 4, 5], 'group3': [6, 7, 8, 9]}
    >>> anova_result = statfi.anova(groups)
    >>> print(anova_result.summary())
    >>> 
    >>> # Generate report
    >>> statfi.generate_report('output_report.html')
    """
    
    def __init__(
        self,
        base_method: str = 'shap',
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        n_jobs: int = -1,
        random_state: Optional[int] = None,
        cache_results: bool = True,
        verbose: bool = True,
        log_level: str = 'INFO'
    ):
        self.base_method = base_method
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cache_results = cache_results
        self.verbose = verbose
        
        # Setup logging
        setup_logger(level=log_level)
        
        # Initialize bootstrap estimator
        self.bootstrap_estimator_ = BootstrapEstimator(
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            n_jobs=n_jobs,
            random_state=random_state,
            cache_dir='.statfi_cache' if cache_results else None,
            verbose=verbose
        )
        
        # Attributes set during fitting
        self.feature_names_ = None
        self.n_features_ = None
        self.is_fitted_ = False
    
    def fit(
        self,
        model_class: Union[type, Callable],
        X: np.ndarray,
        y: np.ndarray,
        model_params: Optional[Dict[str, Any]] = None,
        feature_names: Optional[List[str]] = None,
        importance_params: Optional[Dict[str, Any]] = None
    ) -> 'StatFI':
        """
        Fit StatFI on data.
        
        Parameters
        ----------
        model_class : class or callable
            Model class to instantiate and train
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Training target
        model_params : dict, optional
            Parameters for model initialization
        feature_names : list of str, optional
            Feature names
        importance_params : dict, optional
            Parameters for importance computation
            
        Returns
        -------
        self : StatFI
            Fitted StatFI instance
        """
        logger.info("Fitting StatFI...")
        
        # Fit bootstrap estimator
        self.bootstrap_estimator_.fit(
            model_class=model_class,
            X=X,
            y=y,
            importance_method=self.base_method,
            model_params=model_params,
            importance_params=importance_params,
            feature_names=feature_names
        )
        
        self.feature_names_ = self.bootstrap_estimator_.feature_names_
        self.n_features_ = self.bootstrap_estimator_.n_features_
        self.is_fitted_ = True
        
        logger.info("StatFI fitting completed successfully")
        
        return self
    
    def summary(self, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Get summary of results.
        
        Parameters
        ----------
        top_k : int, optional
            Number of top features to include
            
        Returns
        -------
        summary : dict
            Summary statistics and information
        """
        self._check_is_fitted()
        
        # Get top-k features
        if top_k is None:
            top_k = self.n_features_
        
        indices = np.argsort(self.bootstrap_estimator_.mean_importance_)[::-1][:top_k]
        
        summary = {
            'n_features': self.n_features_,
            'n_bootstrap': self.n_bootstrap,
            'confidence_level': self.confidence_level,
            'top_features': [
                {
                    'rank': i + 1,
                    'name': self.feature_names_[idx],
                    'importance': float(self.bootstrap_estimator_.mean_importance_[idx]),
                    'std': float(self.bootstrap_estimator_.std_importance_[idx]),
                    'ci_lower': float(self.bootstrap_estimator_.ci_lower_[idx]),
                    'ci_upper': float(self.bootstrap_estimator_.ci_upper_[idx])
                }
                for i, idx in enumerate(indices)
            ]
        }
        
        return summary
    
    def test_feature_significance(
        self,
        feature_idx: int,
        alpha: float = 0.05,
        null_value: float = 0.0
    ) -> Dict[str, Any]:
        """
        Test if feature is significantly important.
        
        Parameters
        ----------
        feature_idx : int
            Index of feature to test
        alpha : float, default=0.05
            Significance level
        null_value : float, default=0.0
            Null hypothesis value
            
        Returns
        -------
        result : dict
            Test results with interpretation
        """
        self._check_is_fitted()
        
        return test_feature_significance(
            self.bootstrap_estimator_,
            feature_idx,
            alpha=alpha,
            null_value=null_value
        )
    
    def compare_features(
        self,
        feature_i: int,
        feature_j: int,
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Compare two features statistically.
        
        Parameters
        ----------
        feature_i : int
            Index of first feature
        feature_j : int
            Index of second feature
        alpha : float, default=0.05
            Significance level
            
        Returns
        -------
        result : dict
            Comparison results with interpretation
        """
        self._check_is_fitted()
        
        return compare_features(
            self.bootstrap_estimator_,
            feature_i,
            feature_j,
            alpha=alpha
        )
    
    def anova(
        self,
        feature_groups: Dict[str, List[int]],
        alpha: float = 0.05,
        post_hoc: str = 'tukey'
    ) -> Any:
        """
        Perform ANOVA on feature groups.
        
        Parameters
        ----------
        feature_groups : dict
            Dictionary mapping group names to feature indices
        alpha : float, default=0.05
            Significance level
        post_hoc : str, default='tukey'
            Post-hoc test method
            
        Returns
        -------
        result : ANOVAResult
            ANOVA results
        """
        self._check_is_fitted()
        
        anova_analysis = ANOVAAnalysis(alpha=alpha, post_hoc=post_hoc)
        result = anova_analysis.one_way(
            self.bootstrap_estimator_.bootstrap_samples_,
            feature_groups
        )
        
        return result
    
    def regression_analysis(
        self,
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        feature_characteristics: Optional[np.ndarray] = None
    ) -> Any:
        """
        Model importance as function of characteristics.
        
        Parameters
        ----------
        X_train : ndarray, optional
            Training data (to compute characteristics)
        y_train : ndarray, optional
            Training target (for correlations)
        feature_characteristics : ndarray, optional
            Pre-computed feature characteristics
            
        Returns
        -------
        regression : FeatureImportanceRegression
            Fitted regression model
        """
        self._check_is_fitted()
        
        # Compute or use provided characteristics
        if feature_characteristics is None:
            if X_train is None:
                raise ValueError(
                    "Either feature_characteristics or X_train must be provided"
                )
            feature_characteristics = compute_feature_characteristics(X_train, y_train)
        
        # Fit regression
        regression = FeatureImportanceRegression()
        regression.fit(
            feature_characteristics,
            self.bootstrap_estimator_.mean_importance_
        )
        
        return regression
    
    def plot_importance(
        self,
        top_k: int = 15,
        **kwargs
    ) -> tuple:
        """
        Plot importance with confidence intervals.
        
        Parameters
        ----------
        top_k : int, default=15
            Number of top features to display
        **kwargs : dict
            Additional plotting parameters
            
        Returns
        -------
        fig : Figure
            Matplotlib figure
        ax : Axes
            Matplotlib axes
        """
        self._check_is_fitted()
        
        return plot_importance_with_ci(
            self.bootstrap_estimator_,
            feature_names=self.feature_names_,
            top_k=top_k,
            **kwargs
        )
    
    def plot_distributions(
        self,
        feature_indices: List[int],
        **kwargs
    ) -> tuple:
        """
        Plot bootstrap distributions.
        
        Parameters
        ----------
        feature_indices : list of int
            Features to plot
        **kwargs : dict
            Additional plotting parameters
            
        Returns
        -------
        fig : Figure
            Matplotlib figure
        axes : ndarray
            Array of axes
        """
        self._check_is_fitted()
        
        return plot_bootstrap_distributions(
            self.bootstrap_estimator_,
            feature_indices,
            feature_names=self.feature_names_,
            **kwargs
        )
    
    def generate_report(
        self,
        output_path: str,
        format: str = 'html',
        include_plots: bool = True
    ) -> None:
        """
        Generate comprehensive analysis report.
        
        Parameters
        ----------
        output_path : str
            Output file path
        format : str, default='html'
            Report format: 'html', 'pdf', 'markdown'
        include_plots : bool, default=True
            Whether to include visualizations
        """
        self._check_is_fitted()
        
        logger.info(f"Generating {format} report...")
        
        # Create report content
        lines = []
        lines.append("# StatFI Analysis Report\n")
        lines.append(f"## Summary\n")
        
        summary = self.summary(top_k=20)
        lines.append(f"- Number of features: {summary['n_features']}")
        lines.append(f"- Bootstrap samples: {summary['n_bootstrap']}")
        lines.append(f"- Confidence level: {summary['confidence_level']:.1%}\n")
        
        lines.append(f"## Top Features\n")
        for feat in summary['top_features'][:10]:
            lines.append(
                f"{feat['rank']}. **{feat['name']}**: "
                f"{feat['importance']:.4f} "
                f"(95% CI: [{feat['ci_lower']:.4f}, {feat['ci_upper']:.4f}])"
            )
        
        # Write report
        from pathlib import Path
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        
        logger.info(f"Report saved to {output_path}")
    
    def save(self, filepath: str) -> None:
        """
        Save StatFI results.
        
        Parameters
        ----------
        filepath : str
            Path to save file
        """
        self._check_is_fitted()
        self.bootstrap_estimator_.save(filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'StatFI':
        """
        Load StatFI results.
        
        Parameters
        ----------
        filepath : str
            Path to saved file
            
        Returns
        -------
        statfi : StatFI
            Loaded StatFI instance
        """
        bootstrap_estimator = BootstrapEstimator.load(filepath)
        
        # Create StatFI instance
        statfi = cls(
            n_bootstrap=bootstrap_estimator.n_bootstrap,
            confidence_level=bootstrap_estimator.confidence_level,
            random_state=bootstrap_estimator.random_state
        )
        
        statfi.bootstrap_estimator_ = bootstrap_estimator
        statfi.feature_names_ = bootstrap_estimator.feature_names_
        statfi.n_features_ = bootstrap_estimator.n_features_
        statfi.is_fitted_ = True
        
        return statfi
    
    def _check_is_fitted(self) -> None:
        """Check if StatFI has been fitted."""
        if not self.is_fitted_:
            raise ValueError("StatFI has not been fitted. Call fit() first.")


__all__ = [
    'StatFI',
    'BootstrapEstimator',
    'ImportanceComputer',
    'test_feature_significance',
    'compare_features',
    'ANOVAAnalysis',
    'FeatureImportanceRegression',
    'compute_feature_characteristics',
    'plot_importance_with_ci',
    'plot_bootstrap_distributions',
    'plot_anova_groups',
    'plot_regression_diagnostics',
]
