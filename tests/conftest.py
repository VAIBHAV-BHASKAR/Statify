"""Pytest configuration and fixtures."""

import pytest
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


@pytest.fixture
def classification_data():
    """Generate classification dataset."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        random_state=42
    )
    return X, y


@pytest.fixture
def regression_data():
    """Generate regression dataset."""
    X, y = make_regression(
        n_samples=500,
        n_features=10,
        n_informative=5,
        random_state=42
    )
    return X, y


@pytest.fixture
def small_classification_data():
    """Generate small classification dataset for fast tests."""
    X, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        random_state=42
    )
    return X, y


@pytest.fixture
def trained_classifier(classification_data):
    """Train a classifier."""
    X, y = classification_data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model


@pytest.fixture
def trained_regressor(regression_data):
    """Train a regressor."""
    X, y = regression_data
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model


@pytest.fixture
def feature_names():
    """Get feature names."""
    return [f"feature_{i}" for i in range(10)]


@pytest.fixture
def bootstrap_samples():
    """Generate mock bootstrap samples."""
    np.random.seed(42)
    return np.random.randn(100, 10)
