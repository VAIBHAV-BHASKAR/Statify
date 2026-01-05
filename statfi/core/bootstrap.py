"""Bootstrap-based feature importance estimation."""

import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Union, Callable, Dict, Any, Tuple
import warnings

from sklearn.utils import resample
from scipy import stats

from ..utils.validators import (
    validate_bootstrap_params,
    validate_input_data,
    validate_model
)
from ..utils.parallel import ParallelExecutor
from ..utils.caching import ResultCache
from ..utils.logging import get_logger
from .config import BootstrapConfig


logger = get_logger(__name__)


class BootstrapEstimator:
    """
    Bootstrap-based feature importance estimation.
    
    This class computes feature importance using bootstrap resampling
    to quantify uncertainty and provide confidence intervals.
    
    Parameters
    ----------
    n_bootstrap : int, default=1000
        Number of bootstrap samples
    method : {'nonparametric', 'parametric', 'stratified'}, default='nonparametric'
        Bootstrap method:
        - 'nonparametric': Standard bootstrap resampling
        - 'parametric': Parametric bootstrap (requires distributional assumptions)
        - 'stratified': Stratified bootstrap (preserves class proportions)
    confidence_level : float, default=0.95
        Confidence level for intervals (between 0 and 1)
    ci_method : {'percentile', 'normal', 'bca'}, default='percentile'
        Method for constructing confidence intervals:
        - 'percentile': Percentile method
        - 'normal': Normal approximation
        - 'bca': Bias-corrected and accelerated
    n_jobs : int, default=-1
        Number of parallel jobs (-1 uses all CPUs)
    random_state : int, optional
        Random seed for reproducibility
    cache_dir : str, optional
        Directory for caching bootstrap results
    verbose : bool, default=True
        Show progress bars
        
    Attributes
    ----------
    bootstrap_samples_ : ndarray, shape (n_bootstrap, n_features)
        All bootstrap importance samples
    mean_importance_ : ndarray, shape (n_features,)
        Mean importance across bootstrap samples
    std_importance_ : ndarray, shape (n_features,)
        Standard deviation of importance
    ci_lower_ : ndarray, shape (n_features,)
        Lower confidence bounds
    ci_upper_ : ndarray, shape (n_features,)
        Upper confidence bounds
    convergence_iteration_ : int
        Iteration where convergence was achieved (if checked)
    feature_names_ : list
        Feature names
    n_features_ : int
        Number of features
    is_fitted_ : bool
        Whether the estimator has been fitted
        
    Examples
    --------
    >>> from statfi.core import BootstrapEstimator
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import make_classification
    >>> 
    >>> X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    >>> 
    >>> boot = BootstrapEstimator(n_bootstrap=100, random_state=42)
    >>> boot.fit(RandomForestClassifier, X, y, 
    ...          model_params={'n_estimators': 50, 'random_state': 42})
    >>> 
    >>> print(f"Mean importance: {boot.mean_importance_}")
    >>> ci_lower, ci_upper = boot.get_confidence_intervals()
    >>> print(f"95% CI: [{ci_lower[0]:.3f}, {ci_upper[0]:.3f}]")
    """
    
    def __init__(
        self,
        n_bootstrap: int = 1000,
        method: str = 'nonparametric',
        confidence_level: float = 0.95,
        ci_method: str = 'percentile',
        n_jobs: int = -1,
        random_state: Optional[int] = None,
        cache_dir: Optional[str] = None,
        verbose: bool = True
    ):
        # Validate parameters
        validate_bootstrap_params(n_bootstrap, method, confidence_level, ci_method)
        
        self.n_bootstrap = n_bootstrap
        self.method = method
        self.confidence_level = confidence_level
        self.ci_method = ci_method
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cache_dir = cache_dir
        self.verbose = verbose
        
        # Initialize cache
        self.cache = ResultCache(
            cache_dir=cache_dir if cache_dir else '.statfi_cache',
            enabled=cache_dir is not None
        )
        
        # Attributes set during fitting
        self.bootstrap_samples_ = None
        self.mean_importance_ = None
        self.std_importance_ = None
        self.ci_lower_ = None
        self.ci_upper_ = None
        self.convergence_iteration_ = None
        self.feature_names_ = None
        self.n_features_ = None
        self.is_fitted_ = False
        
        # Set random state
        if random_state is not None:
            np.random.seed(random_state)
    
    def fit(
        self,
        model_class: Union[type, Callable],
        X: np.ndarray,
        y: np.ndarray,
        importance_method: Union[str, Callable] = 'shap',
        model_params: Optional[Dict[str, Any]] = None,
        importance_params: Optional[Dict[str, Any]] = None,
        feature_names: Optional[list] = None
    ) -> 'BootstrapEstimator':
        """
        Compute bootstrap feature importance.
        
        Parameters
        ----------
        model_class : class or callable
            Model class to instantiate and train. Must have fit() and predict() methods.
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Training target
        importance_method : str or callable, default='shap'
            Method for computing importance:
            - 'shap': SHAP values
            - 'lime': LIME explanations
            - 'permutation': Permutation importance
            - Custom callable that takes (model, X, y) and returns importance array
        model_params : dict, optional
            Parameters for model initialization
        importance_params : dict, optional
            Parameters for importance computation
        feature_names : list, optional
            Feature names
            
        Returns
        -------
        self : BootstrapEstimator
            Fitted estimator
        """
        logger.info("Starting bootstrap feature importance estimation")
        
        # Validate inputs
        X, y, feature_names = validate_input_data(X, y, feature_names)
        
        self.feature_names_ = feature_names
        self.n_features_ = X.shape[1]
        
        if model_params is None:
            model_params = {}
        if importance_params is None:
            importance_params = {}
        
        # Check cache
        cache_key = self._get_cache_key(X, y, model_class, model_params, importance_method)
        cached_result = self.cache.get(cache_key)
        
        if cached_result is not None:
            logger.info("Loading results from cache")
            self._load_from_cache(cached_result)
            return self
        
        # Run bootstrap
        logger.info(f"Running {self.n_bootstrap} bootstrap iterations")
        
        executor = ParallelExecutor(
            n_jobs=self.n_jobs,
            show_progress=self.verbose
        )
        
        # Create bootstrap function
        def bootstrap_iteration(iteration: int) -> np.ndarray:
            # Set seed for this iteration
            iter_seed = None if self.random_state is None else self.random_state + iteration
            if iter_seed is not None:
                np.random.seed(iter_seed)
            
            # Generate bootstrap sample
            X_boot, y_boot = self._generate_bootstrap_sample(X, y)
            
            # Train model
            model = model_class(**model_params)
            model.fit(X_boot, y_boot)
            
            # Compute importance
            importance = self._compute_importance(
                model, X_boot, y_boot, importance_method, importance_params
            )
            
            return importance
        
        # Run bootstrap iterations
        self.bootstrap_samples_ = np.array(
            executor.map(
                bootstrap_iteration,
                range(self.n_bootstrap),
                desc="Bootstrap iterations"
            )
        )
        
        # Compute statistics
        self._compute_statistics()
        
        # Check convergence (optional)
        if self.n_bootstrap >= 100:
            self.convergence_iteration_ = self._check_convergence()
        
        self.is_fitted_ = True
        
        # Save to cache
        if self.cache_dir:
            self.cache.set(cache_key, self._get_cache_data())
        
        logger.info("Bootstrap estimation completed")
        
        return self
    
    def _generate_bootstrap_sample(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a bootstrap sample."""
        n_samples = X.shape[0]
        
        if self.method == 'nonparametric':
            # Standard bootstrap
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            return X[indices], y[indices]
        
        elif self.method == 'stratified':
            # Stratified bootstrap (preserves class proportions)
            unique_classes = np.unique(y)
            indices = []
            
            for cls in unique_classes:
                cls_indices = np.where(y == cls)[0]
                n_cls = len(cls_indices)
                boot_indices = np.random.choice(cls_indices, size=n_cls, replace=True)
                indices.extend(boot_indices)
            
            indices = np.array(indices)
            np.random.shuffle(indices)
            return X[indices], y[indices]
        
        elif self.method == 'parametric':
            # Parametric bootstrap (not fully implemented - requires distribution fitting)
            warnings.warn(
                "Parametric bootstrap is experimental. Using nonparametric instead.",
                UserWarning
            )
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            return X[indices], y[indices]
        
        else:
            raise ValueError(f"Unknown bootstrap method: {self.method}")
    
    def _compute_importance(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        method: Union[str, Callable],
        params: Dict[str, Any]
    ) -> np.ndarray:
        """Compute feature importance for a single bootstrap sample."""
        # Import here to avoid circular imports
        from .importance import ImportanceComputer
        
        if callable(method):
            # Custom importance function
            importance = method(model, X, y, **params)
        else:
            # Use ImportanceComputer
            importance = ImportanceComputer.compute(model, X, y, method=method, **params)
        
        # Ensure correct shape
        importance = np.asarray(importance).ravel()
        
        if len(importance) != self.n_features_:
            raise ValueError(
                f"Importance has wrong length: expected {self.n_features_}, "
                f"got {len(importance)}"
            )
        
        return importance
    
    def _compute_statistics(self) -> None:
        """Compute mean, std, and confidence intervals from bootstrap samples."""
        # Mean and std
        self.mean_importance_ = np.mean(self.bootstrap_samples_, axis=0)
        self.std_importance_ = np.std(self.bootstrap_samples_, axis=0, ddof=1)
        
        # Confidence intervals
        if self.ci_method == 'percentile':
            self._compute_percentile_ci()
        elif self.ci_method == 'normal':
            self._compute_normal_ci()
        elif self.ci_method == 'bca':
            self._compute_bca_ci()
    
    def _compute_percentile_ci(self) -> None:
        """Compute percentile confidence intervals."""
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        self.ci_lower_ = np.percentile(self.bootstrap_samples_, lower_percentile, axis=0)
        self.ci_upper_ = np.percentile(self.bootstrap_samples_, upper_percentile, axis=0)
    
    def _compute_normal_ci(self) -> None:
        """Compute normal approximation confidence intervals."""
        alpha = 1 - self.confidence_level
        z_score = stats.norm.ppf(1 - alpha / 2)
        
        margin = z_score * self.std_importance_
        self.ci_lower_ = self.mean_importance_ - margin
        self.ci_upper_ = self.mean_importance_ + margin
    
    def _compute_bca_ci(self) -> None:
        """Compute bias-corrected and accelerated (BCa) confidence intervals."""
        # For now, fall back to percentile method
        # Full BCa requires jackknife estimates which is computationally expensive
        warnings.warn(
            "BCa confidence intervals not fully implemented. Using percentile method.",
            UserWarning
        )
        self._compute_percentile_ci()
    
    def _check_convergence(
        self,
        window: int = 100,
        tolerance: float = 0.01
    ) -> Optional[int]:
        """
        Check if bootstrap distribution has converged.
        
        Parameters
        ----------
        window : int, default=100
            Window size for checking convergence
        tolerance : float, default=0.01
            Tolerance for convergence (relative change)
            
        Returns
        -------
        iteration : int or None
            Iteration where convergence was achieved, or None if not converged
        """
        if self.n_bootstrap < window * 2:
            return None
        
        # Compute running mean
        running_means = np.cumsum(self.bootstrap_samples_, axis=0) / np.arange(1, self.n_bootstrap + 1)[:, np.newaxis]
        
        # Check for convergence (average across features)
        for i in range(window, self.n_bootstrap - window):
            before = running_means[i - window:i].mean(axis=0)
            after = running_means[i:i + window].mean(axis=0)
            
            # Relative change
            rel_change = np.abs(after - before) / (np.abs(before) + 1e-10)
            
            if np.mean(rel_change) < tolerance:
                logger.info(f"Convergence achieved at iteration {i}")
                return i
        
        logger.warning(f"Convergence not achieved after {self.n_bootstrap} iterations")
        return None
    
    def get_confidence_intervals(
        self,
        confidence_level: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get confidence intervals for all features.
        
        Parameters
        ----------
        confidence_level : float, optional
            Confidence level. If None, uses the value from initialization.
            
        Returns
        -------
        ci_lower : ndarray, shape (n_features,)
            Lower confidence bounds
        ci_upper : ndarray, shape (n_features,)
            Upper confidence bounds
        """
        self._check_is_fitted()
        
        if confidence_level is not None and confidence_level != self.confidence_level:
            # Recompute with different confidence level
            alpha = 1 - confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100
            
            ci_lower = np.percentile(self.bootstrap_samples_, lower_percentile, axis=0)
            ci_upper = np.percentile(self.bootstrap_samples_, upper_percentile, axis=0)
            
            return ci_lower, ci_upper
        
        return self.ci_lower_, self.ci_upper_
    
    def get_feature_importance(self, feature_idx: int) -> Dict[str, Any]:
        """
        Get detailed importance information for a specific feature.
        
        Parameters
        ----------
        feature_idx : int
            Index of the feature
            
        Returns
        -------
        info : dict
            Dictionary containing:
            - name: feature name
            - mean: mean importance
            - std: standard deviation
            - ci_lower: lower CI bound
            - ci_upper: upper CI bound
            - samples: all bootstrap samples
        """
        self._check_is_fitted()
        
        if feature_idx < 0 or feature_idx >= self.n_features_:
            raise ValueError(f"feature_idx must be in range [0, {self.n_features_})")
        
        return {
            'name': self.feature_names_[feature_idx],
            'mean': self.mean_importance_[feature_idx],
            'std': self.std_importance_[feature_idx],
            'ci_lower': self.ci_lower_[feature_idx],
            'ci_upper': self.ci_upper_[feature_idx],
            'samples': self.bootstrap_samples_[:, feature_idx]
        }
    
    def save(self, filepath: str) -> None:
        """
        Save bootstrap results to disk.
        
        Parameters
        ----------
        filepath : str
            Path to save file
        """
        self._check_is_fitted()
        
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True, parents=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self._get_cache_data(), f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved bootstrap results to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'BootstrapEstimator':
        """
        Load bootstrap results from disk.
        
        Parameters
        ----------
        filepath : str
            Path to saved file
            
        Returns
        -------
        estimator : BootstrapEstimator
            Loaded estimator
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        # Create new instance
        estimator = cls(
            n_bootstrap=data['n_bootstrap'],
            method=data['method'],
            confidence_level=data['confidence_level'],
            ci_method=data['ci_method'],
            random_state=data['random_state']
        )
        
        # Load data
        estimator._load_from_cache(data)
        
        logger.info(f"Loaded bootstrap results from {filepath}")
        
        return estimator
    
    def _check_is_fitted(self) -> None:
        """Check if estimator has been fitted."""
        if not self.is_fitted_:
            raise ValueError("Estimator has not been fitted. Call fit() first.")
    
    def _get_cache_key(self, X, y, model_class, model_params, importance_method) -> str:
        """Generate cache key from inputs."""
        import hashlib
        
        key_parts = [
            str(X.shape),
            str(y.shape),
            str(model_class.__name__),
            str(sorted(model_params.items())),
            str(importance_method),
            str(self.n_bootstrap),
            str(self.method),
            str(self.random_state)
        ]
        
        key_string = '|'.join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_data(self) -> Dict[str, Any]:
        """Get data for caching."""
        return {
            'bootstrap_samples': self.bootstrap_samples_,
            'mean_importance': self.mean_importance_,
            'std_importance': self.std_importance_,
            'ci_lower': self.ci_lower_,
            'ci_upper': self.ci_upper_,
            'convergence_iteration': self.convergence_iteration_,
            'feature_names': self.feature_names_,
            'n_features': self.n_features_,
            'n_bootstrap': self.n_bootstrap,
            'method': self.method,
            'confidence_level': self.confidence_level,
            'ci_method': self.ci_method,
            'random_state': self.random_state
        }
    
    def _load_from_cache(self, data: Dict[str, Any]) -> None:
        """Load data from cache."""
        self.bootstrap_samples_ = data['bootstrap_samples']
        self.mean_importance_ = data['mean_importance']
        self.std_importance_ = data['std_importance']
        self.ci_lower_ = data['ci_lower']
        self.ci_upper_ = data['ci_upper']
        self.convergence_iteration_ = data['convergence_iteration']
        self.feature_names_ = data['feature_names']
        self.n_features_ = data['n_features']
        self.is_fitted_ = True
