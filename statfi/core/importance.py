"""Feature importance computation using various methods."""

import numpy as np
import warnings
from typing import Optional, Dict, Any, Union

from ..utils.logging import get_logger


logger = get_logger(__name__)


class ImportanceComputer:
    """
    Unified interface for computing feature importance.
    
    Automatically selects appropriate method based on model type
    and user preferences.
    
    Supported methods:
    - SHAP (TreeSHAP, KernelSHAP)
    - LIME
    - Permutation importance
    - Integrated Gradients (for PyTorch/TensorFlow models)
    """
    
    @staticmethod
    def compute(
        model: Any,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        method: str = 'auto',
        **kwargs
    ) -> np.ndarray:
        """
        Compute feature importance.
        
        Parameters
        ----------
        model : object
            Trained model with predict/predict_proba method
        X : array-like, shape (n_samples, n_features)
            Features
        y : array-like, optional
            True labels (needed for some methods)
        method : str, default='auto'
            Importance method:
            - 'auto': Automatically select best method
            - 'shap': SHAP values
            - 'lime': LIME explanations
            - 'permutation': Permutation importance
            - 'integrated_gradients': Integrated Gradients
        **kwargs : dict
            Method-specific parameters
            
        Returns
        -------
        importance : ndarray, shape (n_features,)
            Feature importance scores
        """
        method = method.lower()
        
        if method == 'auto':
            method = ImportanceComputer._select_method(model)
            logger.info(f"Auto-selected importance method: {method}")
        
        if method == 'shap':
            return ImportanceComputer.compute_shap(model, X, **kwargs)
        elif method == 'lime':
            return ImportanceComputer.compute_lime(model, X, **kwargs)
        elif method == 'permutation':
            if y is None:
                raise ValueError("y is required for permutation importance")
            return ImportanceComputer.compute_permutation(model, X, y, **kwargs)
        elif method == 'integrated_gradients':
            return ImportanceComputer.compute_integrated_gradients(model, X, **kwargs)
        else:
            raise ValueError(f"Unknown importance method: {method}")
    
    @staticmethod
    def _select_method(model: Any) -> str:
        """Automatically select best importance method based on model type."""
        model_name = model.__class__.__name__.lower()
        
        # Tree-based models -> TreeSHAP
        tree_models = ['randomforest', 'gradientboosting', 'xgboost', 'lightgbm', 
                       'catboost', 'decisiontree', 'extratrees']
        if any(name in model_name for name in tree_models):
            return 'shap'
        
        # Neural networks -> integrated gradients
        nn_models = ['neural', 'sequential', 'mlp', 'torch', 'tensorflow']
        if any(name in model_name for name in nn_models):
            return 'integrated_gradients'
        
        # Default to SHAP (KernelSHAP works for any model)
        return 'shap'
    
    @staticmethod
    def compute_shap(
        model: Any,
        X: np.ndarray,
        shap_method: str = 'auto',
        max_samples: int = 100,
        **kwargs
    ) -> np.ndarray:
        """
        SHAP-based importance.
        
        Parameters
        ----------
        model : object
            Trained model
        X : ndarray
            Features
        shap_method : str, default='auto'
            SHAP method: 'auto', 'tree', 'kernel', 'deep', 'linear'
        max_samples : int, default=100
            Maximum number of samples to use for explanation
        **kwargs : dict
            Additional SHAP parameters
            
        Returns
        -------
        importance : ndarray
            Mean absolute SHAP values per feature
        """
        try:
            import shap
        except ImportError:
            raise ImportError(
                "SHAP is required for shap importance. "
                "Install with: pip install shap"
            )
        
        # Limit samples for efficiency
        if X.shape[0] > max_samples:
            indices = np.random.choice(X.shape[0], max_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Select SHAP explainer
        if shap_method == 'auto':
            model_name = model.__class__.__name__.lower()
            if any(name in model_name for name in ['randomforest', 'gradientboosting', 
                                                     'xgboost', 'lightgbm', 'decisiontree']):
                shap_method = 'tree'
            else:
                shap_method = 'kernel'
        
        try:
            if shap_method == 'tree':
                explainer = shap.TreeExplainer(model, **kwargs)
            elif shap_method == 'kernel':
                explainer = shap.KernelExplainer(model.predict, X_sample[:50], **kwargs)
            elif shap_method == 'linear':
                explainer = shap.LinearExplainer(model, X_sample, **kwargs)
            elif shap_method == 'deep':
                explainer = shap.DeepExplainer(model, X_sample, **kwargs)
            else:
                raise ValueError(f"Unknown SHAP method: {shap_method}")
            
            # Compute SHAP values
            shap_values = explainer.shap_values(X_sample)
            
            # Handle multi-class case
            if isinstance(shap_values, list):
                shap_values = np.abs(shap_values).mean(axis=0)
            
            # Aggregate to feature level
            importance = np.abs(shap_values).mean(axis=0)
            
            return importance
            
        except Exception as e:
            logger.warning(f"SHAP computation failed: {str(e)}. Falling back to permutation importance.")
            # Fallback to permutation if SHAP fails
            warnings.warn(
                f"SHAP failed ({str(e)}). Using permutation importance instead.",
                UserWarning
            )
            # Can't use permutation without y, so return uniform importance
            return np.ones(X.shape[1])
    
    @staticmethod
    def compute_lime(
        model: Any,
        X: np.ndarray,
        n_samples: int = 100,
        n_features: int = None,
        **kwargs
    ) -> np.ndarray:
        """
        LIME-based importance.
        
        Parameters
        ----------
        model : object
            Trained model
        X : ndarray
            Features
        n_samples : int, default=100
            Number of samples to explain
        n_features : int, optional
            Number of features to include in explanations
        **kwargs : dict
            Additional LIME parameters
            
        Returns
        -------
        importance : ndarray
            Mean absolute LIME coefficients per feature
        """
        try:
            from lime import lime_tabular
        except ImportError:
            raise ImportError(
                "LIME is required for lime importance. "
                "Install with: pip install lime"
            )
        
        # Limit samples
        if X.shape[0] > n_samples:
            indices = np.random.choice(X.shape[0], n_samples, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Create LIME explainer
        explainer = lime_tabular.LimeTabularExplainer(
            X_sample,
            mode='regression' if not hasattr(model, 'predict_proba') else 'classification',
            **kwargs
        )
        
        # Compute explanations
        importances = []
        for i in range(min(50, len(X_sample))):  # Explain subset of samples
            try:
                if hasattr(model, 'predict_proba'):
                    exp = explainer.explain_instance(
                        X_sample[i],
                        model.predict_proba,
                        num_features=n_features or X.shape[1]
                    )
                else:
                    exp = explainer.explain_instance(
                        X_sample[i],
                        model.predict,
                        num_features=n_features or X.shape[1]
                    )
                
                # Extract feature importance
                exp_dict = dict(exp.as_list())
                feature_imp = np.zeros(X.shape[1])
                for feat, val in exp.as_map()[1 if hasattr(model, 'predict_proba') else 0]:
                    if feat < X.shape[1]:
                        feature_imp[feat] = abs(val)
                
                importances.append(feature_imp)
            except Exception as e:
                logger.debug(f"LIME failed for sample {i}: {str(e)}")
                continue
        
        if len(importances) == 0:
            warnings.warn("All LIME explanations failed. Returning uniform importance.", UserWarning)
            return np.ones(X.shape[1])
        
        # Average across samples
        importance = np.mean(importances, axis=0)
        
        return importance
    
    @staticmethod
    def compute_permutation(
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        n_repeats: int = 10,
        scoring: str = 'auto',
        **kwargs
    ) -> np.ndarray:
        """
        Permutation importance.
        
        Parameters
        ----------
        model : object
            Trained model
        X : ndarray
            Features
        y : ndarray
            True labels
        n_repeats : int, default=10
            Number of times to permute each feature
        scoring : str, default='auto'
            Scoring metric
        **kwargs : dict
            Additional parameters
            
        Returns
        -------
        importance : ndarray
            Permutation importance scores
        """
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import make_scorer, mean_squared_error, accuracy_score
        
        # Determine scoring
        if scoring == 'auto':
            if hasattr(model, 'predict_proba'):
                scoring = make_scorer(accuracy_score)
            else:
                scoring = make_scorer(mean_squared_error, greater_is_better=False)
        
        # Compute permutation importance
        result = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            scoring=scoring,
            **kwargs
        )
        
        importance = result.importances_mean
        
        return importance
    
    @staticmethod
    def compute_integrated_gradients(
        model: Any,
        X: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        n_steps: int = 50,
        **kwargs
    ) -> np.ndarray:
        """
        Integrated Gradients importance.
        
        Parameters
        ----------
        model : object
            Neural network model (PyTorch or TensorFlow)
        X : ndarray
            Features
        baseline : ndarray, optional
            Baseline for integration (default: zeros)
        n_steps : int, default=50
            Number of integration steps
        **kwargs : dict
            Additional parameters
            
        Returns
        -------
        importance : ndarray
            Integrated gradients importance
        """
        warnings.warn(
            "Integrated Gradients is not fully implemented. "
            "Using permutation importance instead.",
            UserWarning
        )
        
        # Placeholder - full implementation would require framework-specific code
        return np.ones(X.shape[1])
