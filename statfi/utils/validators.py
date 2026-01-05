"""Input validation utilities for StatFI."""

import numpy as np
import pandas as pd
from typing import Optional, Union, List, Any
import warnings


def validate_bootstrap_params(
    n_bootstrap: int,
    method: str,
    confidence_level: float,
    ci_method: str
) -> None:
    """
    Validate bootstrap parameters.
    
    Parameters
    ----------
    n_bootstrap : int
        Number of bootstrap samples
    method : str
        Bootstrap method
    confidence_level : float
        Confidence level
    ci_method : str
        CI construction method
        
    Raises
    ------
    ValueError
        If parameters are invalid
    """
    if n_bootstrap < 10:
        raise ValueError(f"n_bootstrap must be >= 10, got {n_bootstrap}")
    
    if n_bootstrap < 100:
        warnings.warn(
            f"n_bootstrap={n_bootstrap} is very small. "
            "Consider using at least 100 for reliable results.",
            UserWarning
        )
    
    valid_methods = ['nonparametric', 'parametric', 'stratified']
    if method not in valid_methods:
        raise ValueError(
            f"method must be one of {valid_methods}, got '{method}'"
        )
    
    if not 0 < confidence_level < 1:
        raise ValueError(
            f"confidence_level must be between 0 and 1, got {confidence_level}"
        )
    
    valid_ci_methods = ['percentile', 'normal', 'bca']
    if ci_method not in valid_ci_methods:
        raise ValueError(
            f"ci_method must be one of {valid_ci_methods}, got '{ci_method}'"
        )


def validate_input_data(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series, None],
    feature_names: Optional[List[str]] = None,
    require_y: bool = True
) -> tuple:
    """
    Validate input data format and content.
    
    Parameters
    ----------
    X : array-like or DataFrame
        Feature matrix
    y : array-like or None
        Target variable
    feature_names : list of str, optional
        Feature names
    require_y : bool, default=True
        Whether y is required
        
    Returns
    -------
    X : ndarray
        Validated feature matrix
    y : ndarray or None
        Validated target
    feature_names : list
        Validated feature names
        
    Raises
    ------
    ValueError
        If data is invalid
    """
    # Convert to numpy arrays
    if isinstance(X, pd.DataFrame):
        if feature_names is None:
            feature_names = X.columns.tolist()
        X = X.values
    else:
        X = np.asarray(X)
    
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got {X.ndim} dimensions")
    
    if X.shape[0] == 0:
        raise ValueError("X has 0 samples")
    
    if X.shape[1] == 0:
        raise ValueError("X has 0 features")
    
    # Check for all NaN columns
    if np.all(np.isnan(X), axis=0).any():
        raise ValueError("X has columns with all NaN values")
    
    # Handle y
    if y is not None:
        if isinstance(y, pd.Series):
            y = y.values
        else:
            y = np.asarray(y)
        
        if y.ndim > 2:
            raise ValueError(f"y must be 1 or 2-dimensional, got {y.ndim} dimensions")
        
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        
        if len(y) != X.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples. "
                f"Got X: {X.shape[0]}, y: {len(y)}"
            )
    elif require_y:
        raise ValueError("y is required but was None")
    
    # Handle feature names
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    else:
        feature_names = list(feature_names)
        if len(feature_names) != X.shape[1]:
            raise ValueError(
                f"Number of feature_names ({len(feature_names)}) "
                f"does not match number of features ({X.shape[1]})"
            )
    
    # Check for duplicates
    if len(feature_names) != len(set(feature_names)):
        warnings.warn("Duplicate feature names detected", UserWarning)
    
    return X, y, feature_names


def validate_model(model: Any, X: np.ndarray, y: np.ndarray = None) -> None:
    """
    Check if model has required methods.
    
    Parameters
    ----------
    model : object
        Model to validate
    X : ndarray
        Sample data for testing
    y : ndarray, optional
        Sample target for testing
        
    Raises
    ------
    ValueError
        If model doesn't have required methods
    """
    if not hasattr(model, 'predict'):
        raise ValueError("Model must have a 'predict' method")
    
    # Try to make a prediction
    try:
        if hasattr(model, 'predict_proba'):
            # Classification model
            _ = model.predict_proba(X[:1])
        else:
            # Regression model
            _ = model.predict(X[:1])
    except Exception as e:
        raise ValueError(f"Model prediction failed: {str(e)}")


def validate_feature_indices(
    indices: Union[int, List[int], np.ndarray],
    n_features: int
) -> np.ndarray:
    """
    Validate feature indices.
    
    Parameters
    ----------
    indices : int or array-like
        Feature indices to validate
    n_features : int
        Total number of features
        
    Returns
    -------
    indices : ndarray
        Validated indices
        
    Raises
    ------
    ValueError
        If indices are invalid
    """
    if isinstance(indices, int):
        indices = np.array([indices])
    else:
        indices = np.asarray(indices)
    
    if indices.ndim != 1:
        raise ValueError("indices must be 1-dimensional")
    
    if len(indices) == 0:
        raise ValueError("indices is empty")
    
    if np.any(indices < 0) or np.any(indices >= n_features):
        raise ValueError(
            f"All indices must be in range [0, {n_features}), "
            f"got min={indices.min()}, max={indices.max()}"
        )
    
    return indices


def validate_groups(
    groups: dict,
    n_features: int
) -> dict:
    """
    Validate feature groups for ANOVA.
    
    Parameters
    ----------
    groups : dict
        Dictionary mapping group names to feature indices
    n_features : int
        Total number of features
        
    Returns
    -------
    groups : dict
        Validated groups
        
    Raises
    ------
    ValueError
        If groups are invalid
    """
    if not isinstance(groups, dict):
        raise ValueError("groups must be a dictionary")
    
    if len(groups) < 2:
        raise ValueError("Must have at least 2 groups for ANOVA")
    
    validated_groups = {}
    all_indices = []
    
    for name, indices in groups.items():
        if not isinstance(name, str):
            raise ValueError("Group names must be strings")
        
        indices = validate_feature_indices(indices, n_features)
        
        if len(indices) == 0:
            raise ValueError(f"Group '{name}' is empty")
        
        validated_groups[name] = indices
        all_indices.extend(indices)
    
    # Check for overlapping groups
    if len(all_indices) != len(set(all_indices)):
        warnings.warn("Feature groups overlap", UserWarning)
    
    return validated_groups


def validate_alpha(alpha: float) -> None:
    """
    Validate significance level.
    
    Parameters
    ----------
    alpha : float
        Significance level
        
    Raises
    ------
    ValueError
        If alpha is invalid
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    
    if alpha > 0.2:
        warnings.warn(
            f"alpha={alpha} is quite large. Common values are 0.05 or 0.01.",
            UserWarning
        )
