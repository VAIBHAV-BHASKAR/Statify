"""Tests for regression module."""

import pytest
import numpy as np
import pandas as pd

from statfi.statistical import (
    FeatureImportanceRegression,
    RegressionSummary,
    compute_feature_characteristics
)


def test_regression_init():
    """Test regression initialization."""
    reg = FeatureImportanceRegression(regularization=None)
    assert reg.regularization is None
    
    reg = FeatureImportanceRegression(regularization='ridge', alpha=1.0)
    assert reg.regularization == 'ridge'
    assert reg.alpha == 1.0


def test_regression_fit():
    """Test regression fitting."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    assert reg.is_fitted_
    assert reg.model_ is not None


def test_regression_predict():
    """Test regression prediction."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    y_pred = reg.predict(X)
    assert len(y_pred) == len(y)


def test_regression_summary():
    """Test regression summary."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    summary = reg.summary()
    assert isinstance(summary, RegressionSummary)
    assert hasattr(summary, 'r_squared')
    assert hasattr(summary, 'adj_r_squared')
    assert hasattr(summary, 'f_statistic')


def test_regression_diagnostics():
    """Test regression diagnostics."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    diagnostics = reg.diagnostics()
    assert 'residuals' in diagnostics
    assert 'fitted_values' in diagnostics
    assert 'leverage' in diagnostics
    assert 'cooks_distance' in diagnostics


def test_regression_assumptions():
    """Test assumption checking."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    assumptions = reg.check_assumptions()
    assert 'linearity' in assumptions
    assert 'independence' in assumptions
    assert 'homoscedasticity' in assumptions
    assert 'normality' in assumptions
    assert 'multicollinearity' in assumptions


def test_compute_feature_characteristics(classification_data):
    """Test feature characteristics computation."""
    X, y = classification_data
    
    characteristics = compute_feature_characteristics(X, y)
    
    assert isinstance(characteristics, pd.DataFrame)
    assert 'variance' in characteristics.columns
    assert 'mean' in characteristics.columns
    assert 'skewness' in characteristics.columns
    assert 'target_correlation' in characteristics.columns
    assert len(characteristics) == X.shape[1]


def test_regression_with_dataframe():
    """Test regression with DataFrame input."""
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 5), columns=[f'X{i}' for i in range(5)])
    y = X.values @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    reg = FeatureImportanceRegression()
    reg.fit(X, y)
    
    assert reg.feature_names_ == list(X.columns)


def test_regression_regularization():
    """Test different regularization methods."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(100) * 0.1
    
    for method in [None, 'ridge', 'lasso', 'elasticnet']:
        reg = FeatureImportanceRegression(regularization=method)
        reg.fit(X, y)
        assert reg.is_fitted_


def test_regression_invalid_regularization():
    """Test invalid regularization method."""
    with pytest.raises(ValueError):
        FeatureImportanceRegression(regularization='invalid')


def test_regression_not_fitted_error():
    """Test error when not fitted."""
    reg = FeatureImportanceRegression()
    
    with pytest.raises(ValueError, match="not been fitted"):
        reg.predict(np.random.randn(10, 5))
