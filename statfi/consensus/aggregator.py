"""
Consensus Aggregator for multi-model feature importance.

This module provides functionality for aggregating feature importance
across multiple model architectures using meta-analysis techniques.
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional, Union, Dict, List, Any, Tuple
import warnings

from scipy import stats

from ..core.bootstrap import BootstrapEstimator
from ..utils.validators import validate_input_data
from ..utils.logging import get_logger
from .results import ConsensusResult, AgreementResult


logger = get_logger(__name__)


class ConsensusAggregator:
    """
    Aggregate feature importance across multiple model types.
    
    Uses random-effects meta-analysis to combine estimates while
    accounting for between-model heterogeneity.
    
    Parameters
    ----------
    meta_method : str, default='reml'
        Meta-analysis method: 'reml', 'dl' (DerSimonian-Laird), 'pm'
    n_bootstrap : int, default=500
        Bootstrap samples per model
    n_jobs : int, default=-1
        Number of parallel jobs (-1 uses all CPUs)
    random_state : int, optional
        Random seed for reproducibility
        
    Attributes
    ----------
    model_names_ : List[str]
        Names of fitted models
    per_model_importance_ : Dict[str, np.ndarray]
        Importance values per model
    per_model_ci_ : Dict[str, np.ndarray]
        Confidence intervals per model
    per_model_variance_ : Dict[str, np.ndarray]
        Variance estimates per model
    feature_names_ : List[str]
        Feature names
    n_features_ : int
        Number of features
    is_fitted_ : bool
        Whether the aggregator has been fitted
        
    Examples
    --------
    >>> from statfi.consensus import ConsensusAggregator
    >>> from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.datasets import make_classification
    >>> 
    >>> X, y = make_classification(n_samples=500, n_features=10, random_state=42)
    >>> 
    >>> aggregator = ConsensusAggregator(n_bootstrap=100, random_state=42)
    >>> aggregator.fit(
    ...     [RandomForestClassifier, GradientBoostingClassifier, LogisticRegression],
    ...     X, y
    ... )
    >>> 
    >>> result = aggregator.consensus_importance()
    >>> print(result.summary())
    """
    
    # Valid meta-analysis methods
    VALID_META_METHODS = {'reml', 'dl', 'pm'}
    
    def __init__(
        self,
        meta_method: str = 'reml',
        n_bootstrap: int = 500,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ):
        # Validate meta_method
        if meta_method not in self.VALID_META_METHODS:
            raise ValueError(
                f"Invalid meta_method '{meta_method}'. "
                f"Must be one of: {', '.join(sorted(self.VALID_META_METHODS))}"
            )
        
        # Validate n_bootstrap
        if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
            raise ValueError(
                f"n_bootstrap must be a positive integer, got {n_bootstrap}"
            )
        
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
        
        # Meta-analysis results (computed lazily)
        self._consensus_result: Optional[ConsensusResult] = None

    def fit(
        self,
        model_classes: List[type],
        X: np.ndarray,
        y: np.ndarray,
        model_params: Optional[List[Dict]] = None,
        importance_method: str = 'permutation',
        feature_names: Optional[List[str]] = None
    ) -> 'ConsensusAggregator':
        """
        Fit multiple models and compute bootstrap importance for each.
        
        Parameters
        ----------
        model_classes : List[type]
            List of model classes to fit. Each must have fit() and predict() methods.
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Training target
        model_params : List[Dict], optional
            Parameters for each model. If None, uses default parameters.
            If provided, must have same length as model_classes.
        importance_method : str, default='permutation'
            Method for computing importance: 'shap', 'permutation', etc.
        feature_names : List[str], optional
            Feature names
            
        Returns
        -------
        self : ConsensusAggregator
            Fitted aggregator
        """
        logger.info("Starting multi-model consensus importance estimation")
        
        # Validate inputs
        X, y, feature_names = validate_input_data(X, y, feature_names)
        
        self.feature_names_ = feature_names
        self.n_features_ = X.shape[1]
        
        # Validate model_classes
        if not model_classes:
            raise ValueError("model_classes cannot be empty")
        
        # Validate model_params
        if model_params is None:
            model_params = [{}] * len(model_classes)
        elif len(model_params) != len(model_classes):
            raise ValueError(
                f"model_params length ({len(model_params)}) must match "
                f"model_classes length ({len(model_classes)})"
            )
        
        # Clear previous results
        self.model_names_ = []
        self.per_model_importance_ = {}
        self.per_model_ci_ = {}
        self.per_model_variance_ = {}
        self._consensus_result = None
        
        # Fit each model and compute bootstrap importance
        for i, (model_class, params) in enumerate(zip(model_classes, model_params)):
            model_name = self._get_model_name(model_class, i)
            logger.info(f"Fitting model {i+1}/{len(model_classes)}: {model_name}")
            
            # Create bootstrap estimator for this model
            bootstrap = BootstrapEstimator(
                n_bootstrap=self.n_bootstrap,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=False
            )
            
            # Fit and compute importance
            bootstrap.fit(
                model_class=model_class,
                X=X,
                y=y,
                importance_method=importance_method,
                model_params=params,
                feature_names=feature_names
            )
            
            # Store results
            self.model_names_.append(model_name)
            self.per_model_importance_[model_name] = bootstrap.mean_importance_
            self.per_model_ci_[model_name] = np.column_stack([
                bootstrap.ci_lower_,
                bootstrap.ci_upper_
            ])
            # Variance is std^2
            self.per_model_variance_[model_name] = bootstrap.std_importance_ ** 2
        
        self.is_fitted_ = True
        logger.info(f"Fitted {len(self.model_names_)} models successfully")
        
        return self
    
    def _get_model_name(self, model_class: type, index: int) -> str:
        """Get a unique name for a model class."""
        base_name = getattr(model_class, '__name__', f'Model_{index}')
        
        # Ensure uniqueness
        if base_name in self.model_names_:
            count = sum(1 for n in self.model_names_ if n.startswith(base_name))
            return f"{base_name}_{count + 1}"
        
        return base_name
    
    def _check_is_fitted(self) -> None:
        """Check if aggregator has been fitted."""
        if not self.is_fitted_:
            raise ValueError("ConsensusAggregator has not been fitted. Call fit() first.")

    def _meta_analyze(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform random-effects meta-analysis across models.
        
        Implements DerSimonian-Laird (DL) or REML estimation for
        between-model heterogeneity.
        
        Returns
        -------
        consensus_importance : np.ndarray
            Weighted average importance. Shape: (n_features,)
        consensus_ci : np.ndarray
            Confidence intervals. Shape: (n_features, 2)
        heterogeneity_i2 : np.ndarray
            I² statistic per feature. Shape: (n_features,)
        heterogeneity_q : np.ndarray
            Cochran's Q statistic per feature. Shape: (n_features,)
        heterogeneity_p : np.ndarray
            P-value for heterogeneity test. Shape: (n_features,)
        model_weights : np.ndarray
            Weights for each model. Shape: (n_models, n_features)
        """
        self._check_is_fitted()
        
        n_models = len(self.model_names_)
        n_features = self.n_features_
        
        # Stack importance and variance arrays
        # Shape: (n_models, n_features)
        importance_matrix = np.array([
            self.per_model_importance_[name] for name in self.model_names_
        ])
        variance_matrix = np.array([
            self.per_model_variance_[name] for name in self.model_names_
        ])
        
        # Initialize output arrays
        consensus_importance = np.zeros(n_features)
        consensus_ci = np.zeros((n_features, 2))
        heterogeneity_i2 = np.zeros(n_features)
        heterogeneity_q = np.zeros(n_features)
        heterogeneity_p = np.zeros(n_features)
        model_weights = np.zeros((n_models, n_features))
        
        # Perform meta-analysis for each feature
        for f_idx in range(n_features):
            effects = importance_matrix[:, f_idx]
            variances = variance_matrix[:, f_idx]
            
            # Handle zero or very small variances
            variances = np.maximum(variances, 1e-10)
            
            # Compute fixed-effect weights
            w_fixed = 1.0 / variances
            
            # Compute fixed-effect estimate
            theta_fixed = np.sum(w_fixed * effects) / np.sum(w_fixed)
            
            # Compute Cochran's Q statistic
            Q = np.sum(w_fixed * (effects - theta_fixed) ** 2)
            df = n_models - 1
            
            # P-value for heterogeneity test
            p_het = 1 - stats.chi2.cdf(Q, df) if df > 0 else 1.0
            
            # Estimate between-study variance (tau²)
            if self.meta_method == 'dl':
                # DerSimonian-Laird estimator
                tau2 = self._estimate_tau2_dl(Q, w_fixed, df)
            elif self.meta_method == 'reml':
                # REML estimator (simplified version)
                tau2 = self._estimate_tau2_reml(effects, variances)
            else:  # 'pm' - Paule-Mandel
                tau2 = self._estimate_tau2_pm(effects, variances)
            
            # Compute random-effects weights
            w_random = 1.0 / (variances + tau2)
            
            # Normalize weights
            w_sum = np.sum(w_random)
            w_normalized = w_random / w_sum if w_sum > 0 else np.ones(n_models) / n_models
            
            # Compute consensus estimate (weighted average)
            theta_random = np.sum(w_normalized * effects)
            
            # Compute standard error of consensus estimate
            se_random = np.sqrt(1.0 / np.sum(w_random)) if np.sum(w_random) > 0 else 0.0
            
            # Compute 95% confidence interval
            z = stats.norm.ppf(0.975)
            ci_lower = theta_random - z * se_random
            ci_upper = theta_random + z * se_random
            
            # Compute I² statistic
            # I² = (Q - df) / Q * 100, bounded to [0, 100]
            if Q > 0 and df > 0:
                i2 = max(0, (Q - df) / Q * 100)
            else:
                i2 = 0.0
            
            # Store results
            consensus_importance[f_idx] = theta_random
            consensus_ci[f_idx, 0] = ci_lower
            consensus_ci[f_idx, 1] = ci_upper
            heterogeneity_i2[f_idx] = i2
            heterogeneity_q[f_idx] = Q
            heterogeneity_p[f_idx] = p_het
            model_weights[:, f_idx] = w_normalized
        
        return (
            consensus_importance,
            consensus_ci,
            heterogeneity_i2,
            heterogeneity_q,
            heterogeneity_p,
            model_weights
        )
    
    def _estimate_tau2_dl(
        self,
        Q: float,
        w: np.ndarray,
        df: int
    ) -> float:
        """
        Estimate between-study variance using DerSimonian-Laird method.
        
        Parameters
        ----------
        Q : float
            Cochran's Q statistic
        w : np.ndarray
            Fixed-effect weights
        df : int
            Degrees of freedom
            
        Returns
        -------
        tau2 : float
            Estimated between-study variance
        """
        if df <= 0:
            return 0.0
        
        # DL estimator: tau² = (Q - df) / C
        # where C = sum(w) - sum(w²)/sum(w)
        w_sum = np.sum(w)
        w_sq_sum = np.sum(w ** 2)
        
        C = w_sum - w_sq_sum / w_sum if w_sum > 0 else 1.0
        
        tau2 = max(0, (Q - df) / C)
        
        return tau2
    
    def _estimate_tau2_reml(
        self,
        effects: np.ndarray,
        variances: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6
    ) -> float:
        """
        Estimate between-study variance using REML (simplified).
        
        Uses iterative approach starting from DL estimate.
        
        Parameters
        ----------
        effects : np.ndarray
            Effect estimates from each model
        variances : np.ndarray
            Within-model variances
        max_iter : int
            Maximum iterations
        tol : float
            Convergence tolerance
            
        Returns
        -------
        tau2 : float
            Estimated between-study variance
        """
        n = len(effects)
        if n <= 1:
            return 0.0
        
        # Start with DL estimate
        w_fixed = 1.0 / variances
        theta_fixed = np.sum(w_fixed * effects) / np.sum(w_fixed)
        Q = np.sum(w_fixed * (effects - theta_fixed) ** 2)
        tau2 = self._estimate_tau2_dl(Q, w_fixed, n - 1)
        
        # Iterative REML
        for _ in range(max_iter):
            tau2_old = tau2
            
            # Update weights
            w = 1.0 / (variances + tau2)
            w_sum = np.sum(w)
            
            # Update theta
            theta = np.sum(w * effects) / w_sum
            
            # Update tau² using REML update
            # tau² = sum(w²(effects - theta)² - w) / sum(w²)
            residuals = effects - theta
            w_sq = w ** 2
            
            numerator = np.sum(w_sq * residuals ** 2) - np.sum(w)
            denominator = np.sum(w_sq)
            
            if denominator > 0:
                tau2 = max(0, tau2 + numerator / denominator)
            
            # Check convergence
            if abs(tau2 - tau2_old) < tol:
                break
        
        return tau2
    
    def _estimate_tau2_pm(
        self,
        effects: np.ndarray,
        variances: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6
    ) -> float:
        """
        Estimate between-study variance using Paule-Mandel method.
        
        Parameters
        ----------
        effects : np.ndarray
            Effect estimates from each model
        variances : np.ndarray
            Within-model variances
        max_iter : int
            Maximum iterations
        tol : float
            Convergence tolerance
            
        Returns
        -------
        tau2 : float
            Estimated between-study variance
        """
        n = len(effects)
        if n <= 1:
            return 0.0
        
        df = n - 1
        
        # Start with DL estimate
        w_fixed = 1.0 / variances
        theta_fixed = np.sum(w_fixed * effects) / np.sum(w_fixed)
        Q = np.sum(w_fixed * (effects - theta_fixed) ** 2)
        tau2 = self._estimate_tau2_dl(Q, w_fixed, df)
        
        # Iterative PM
        for _ in range(max_iter):
            tau2_old = tau2
            
            # Update weights
            w = 1.0 / (variances + tau2)
            w_sum = np.sum(w)
            
            # Update theta
            theta = np.sum(w * effects) / w_sum
            
            # Compute Q with current weights
            Q_current = np.sum(w * (effects - theta) ** 2)
            
            # PM update: solve Q = df for tau²
            # This is done iteratively
            if Q_current > df:
                # Need to increase tau²
                tau2 = tau2 * 1.1 + 0.01
            elif Q_current < df:
                # Need to decrease tau²
                tau2 = max(0, tau2 * 0.9)
            
            # Check convergence
            if abs(tau2 - tau2_old) < tol:
                break
        
        return tau2

    def consensus_importance(self) -> ConsensusResult:
        """
        Get aggregated importance with uncertainty.
        
        Returns
        -------
        result : ConsensusResult
            Contains:
            - consensus_importance: aggregated importance per feature
            - consensus_ci: confidence intervals
            - heterogeneity_i2: I² statistic per feature
            - heterogeneity_q: Cochran's Q statistic per feature
            - heterogeneity_p: P-value for heterogeneity test
            - model_weights: contribution of each model
            - per_model_importance: individual model results
            - high_heterogeneity_warning: features with I² > 75%
        """
        self._check_is_fitted()
        
        # Return cached result if available
        if self._consensus_result is not None:
            return self._consensus_result
        
        # Perform meta-analysis
        (
            consensus_imp,
            consensus_ci,
            het_i2,
            het_q,
            het_p,
            weights
        ) = self._meta_analyze()
        
        # Identify features with high heterogeneity (I² > 75%)
        high_het_features = []
        for f_idx in range(self.n_features_):
            if het_i2[f_idx] > 75:
                feat_name = self.feature_names_[f_idx] if self.feature_names_ else f"feature_{f_idx}"
                high_het_features.append(feat_name)
        
        # Log warning if high heterogeneity detected
        if high_het_features:
            n_high = len(high_het_features)
            logger.warning(
                f"High heterogeneity (I² > 75%) detected for {n_high} features. "
                f"Consider examining model-specific results."
            )
        
        # Create result object
        self._consensus_result = ConsensusResult(
            model_names=self.model_names_.copy(),
            consensus_importance=consensus_imp,
            consensus_ci=consensus_ci,
            heterogeneity_i2=het_i2,
            heterogeneity_q=het_q,
            heterogeneity_p=het_p,
            model_weights=weights,
            per_model_importance=self.per_model_importance_.copy(),
            per_model_ci=self.per_model_ci_.copy(),
            high_heterogeneity_warning=high_het_features,
            feature_names=self.feature_names_,
            meta_method=self.meta_method
        )
        
        return self._consensus_result
    
    def save(self, filepath: str) -> None:
        """
        Save consensus aggregator results to disk.
        
        Parameters
        ----------
        filepath : str
            Path to save file
        """
        self._check_is_fitted()
        
        filepath = Path(filepath)
        filepath.parent.mkdir(exist_ok=True, parents=True)
        
        data = {
            'meta_method': self.meta_method,
            'n_bootstrap': self.n_bootstrap,
            'random_state': self.random_state,
            'model_names': self.model_names_,
            'per_model_importance': self.per_model_importance_,
            'per_model_ci': self.per_model_ci_,
            'per_model_variance': self.per_model_variance_,
            'feature_names': self.feature_names_,
            'n_features': self.n_features_,
        }
        
        # Include consensus result if computed
        if self._consensus_result is not None:
            data['consensus_result'] = {
                'consensus_importance': self._consensus_result.consensus_importance,
                'consensus_ci': self._consensus_result.consensus_ci,
                'heterogeneity_i2': self._consensus_result.heterogeneity_i2,
                'heterogeneity_q': self._consensus_result.heterogeneity_q,
                'heterogeneity_p': self._consensus_result.heterogeneity_p,
                'model_weights': self._consensus_result.model_weights,
                'high_heterogeneity_warning': self._consensus_result.high_heterogeneity_warning,
            }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved consensus results to {filepath}")
    
    def agreement_analysis(
        self,
        consensus_threshold: float = 0.8,
        controversy_threshold: float = 0.5
    ) -> AgreementResult:
        """
        Analyze cross-model agreement on feature importance.
        
        Computes pairwise Spearman correlations of feature rankings across
        models, identifies consensus features (high agreement) and 
        controversial features (low agreement), and computes stability scores.
        
        Parameters
        ----------
        consensus_threshold : float, default=0.8
            Minimum stability score for a feature to be considered "consensus".
            Features with stability >= this threshold are in consensus_features.
        controversy_threshold : float, default=0.5
            Maximum stability score for a feature to be considered "controversial".
            Features with stability <= this threshold are in controversial_features.
            
        Returns
        -------
        result : AgreementResult
            Contains:
            - rank_correlations: pairwise Spearman correlations
            - mean_correlation: average pairwise correlation
            - consensus_features: features with high agreement
            - controversial_features: features with low agreement
            - stability_scores: per-feature stability scores
            - agreement_matrix: visualization-ready matrix
        """
        self._check_is_fitted()
        
        n_models = len(self.model_names_)
        n_features = self.n_features_
        feature_names = self.feature_names_ or [f"feature_{i}" for i in range(n_features)]
        
        # Build importance matrix: (n_models, n_features)
        importance_matrix = np.array([
            self.per_model_importance_[name] for name in self.model_names_
        ])
        
        # Compute rankings for each model (1 = most important)
        # Use negative importance so argsort gives descending order
        rankings = np.zeros_like(importance_matrix)
        for m_idx in range(n_models):
            # argsort of negative gives indices in descending order
            order = np.argsort(-np.abs(importance_matrix[m_idx]))
            # Assign ranks (1-based)
            rankings[m_idx, order] = np.arange(1, n_features + 1)
        
        # Compute pairwise Spearman correlations
        agreement_matrix = np.ones((n_models, n_models))
        correlation_records = []
        
        for i in range(n_models):
            for j in range(n_models):
                if i != j:
                    # Spearman correlation between rankings
                    corr, _ = stats.spearmanr(rankings[i], rankings[j])
                    agreement_matrix[i, j] = corr
                    
                    if i < j:  # Only record each pair once
                        correlation_records.append({
                            'model_1': self.model_names_[i],
                            'model_2': self.model_names_[j],
                            'correlation': corr
                        })
        
        # Create correlation DataFrame
        rank_correlations = pd.DataFrame(correlation_records)
        
        # Compute mean correlation (upper triangle only)
        if len(correlation_records) > 0:
            mean_correlation = np.mean([r['correlation'] for r in correlation_records])
        else:
            mean_correlation = 1.0  # Single model case
        
        # Compute stability scores per feature
        # Stability = 1 - normalized variance of ranks across models
        stability_scores = np.zeros(n_features)
        
        for f_idx in range(n_features):
            feature_ranks = rankings[:, f_idx]
            
            # Variance of ranks, normalized by max possible variance
            # Max variance occurs when ranks are evenly split between 1 and n_features
            rank_variance = np.var(feature_ranks)
            max_variance = ((n_features - 1) ** 2) / 4  # Approximate max variance
            
            if max_variance > 0:
                normalized_variance = min(rank_variance / max_variance, 1.0)
                stability_scores[f_idx] = 1.0 - normalized_variance
            else:
                stability_scores[f_idx] = 1.0
        
        # Identify consensus and controversial features
        consensus_features = []
        controversial_features = []
        
        for f_idx in range(n_features):
            feat_name = feature_names[f_idx]
            stability = stability_scores[f_idx]
            
            if stability >= consensus_threshold:
                consensus_features.append(feat_name)
            elif stability <= controversy_threshold:
                controversial_features.append(feat_name)
        
        return AgreementResult(
            rank_correlations=rank_correlations,
            mean_correlation=mean_correlation,
            consensus_features=consensus_features,
            controversial_features=controversial_features,
            stability_scores=stability_scores,
            agreement_matrix=agreement_matrix,
            feature_names=feature_names,
            consensus_threshold=consensus_threshold,
            controversy_threshold=controversy_threshold
        )

    @classmethod
    def load(cls, filepath: str) -> 'ConsensusAggregator':
        """
        Load consensus aggregator results from disk.
        
        Parameters
        ----------
        filepath : str
            Path to saved file
            
        Returns
        -------
        aggregator : ConsensusAggregator
            Loaded aggregator
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        # Create new instance
        aggregator = cls(
            meta_method=data['meta_method'],
            n_bootstrap=data['n_bootstrap'],
            random_state=data['random_state']
        )
        
        # Restore state
        aggregator.model_names_ = data['model_names']
        aggregator.per_model_importance_ = data['per_model_importance']
        aggregator.per_model_ci_ = data['per_model_ci']
        aggregator.per_model_variance_ = data['per_model_variance']
        aggregator.feature_names_ = data['feature_names']
        aggregator.n_features_ = data['n_features']
        aggregator.is_fitted_ = True
        
        # Restore consensus result if present
        if 'consensus_result' in data:
            cr = data['consensus_result']
            aggregator._consensus_result = ConsensusResult(
                model_names=aggregator.model_names_.copy(),
                consensus_importance=cr['consensus_importance'],
                consensus_ci=cr['consensus_ci'],
                heterogeneity_i2=cr['heterogeneity_i2'],
                heterogeneity_q=cr['heterogeneity_q'],
                heterogeneity_p=cr['heterogeneity_p'],
                model_weights=cr['model_weights'],
                per_model_importance=aggregator.per_model_importance_.copy(),
                per_model_ci=aggregator.per_model_ci_.copy(),
                high_heterogeneity_warning=cr['high_heterogeneity_warning'],
                feature_names=aggregator.feature_names_,
                meta_method=aggregator.meta_method
            )
        
        logger.info(f"Loaded consensus results from {filepath}")
        
        return aggregator
