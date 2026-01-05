"""Tests for bootstrap module."""

import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from statfi.core import BootstrapEstimator


def test_bootstrap_estimator_init():
    """Test BootstrapEstimator initialization."""
    boot = BootstrapEstimator(n_bootstrap=100, random_state=42)
    
    assert boot.n_bootstrap == 100
    assert boot.random_state == 42
    assert not boot.is_fitted_


def test_bootstrap_estimator_fit(small_classification_data):
    """Test BootstrapEstimator fitting."""
    X, y = small_classification_data
    
    boot = BootstrapEstimator(n_bootstrap=10, random_state=42, verbose=False)
    boot.fit(
        RandomForestClassifier,
        X, y,
        model_params={'n_estimators': 5, 'random_state': 42}
    )
    
    assert boot.is_fitted_
    assert boot.bootstrap_samples_.shape == (10, X.shape[1])
    assert boot.mean_importance_ is not None
    assert boot.std_importance_ is not None
    assert boot.ci_lower_ is not None
    assert boot.ci_upper_ is not None


def test_bootstrap_confidence_intervals(small_classification_data):
    """Test confidence interval computation."""
    X, y = small_classification_data
    
    boot = BootstrapEstimator(
        n_bootstrap=20,
        confidence_level=0.95,
        random_state=42,
        verbose=False
    )
    boot.fit(
        RandomForestClassifier,
        X, y,
        model_params={'n_estimators': 5, 'random_state': 42}
    )
    
    ci_lower, ci_upper = boot.get_confidence_intervals()
    
    assert len(ci_lower) == X.shape[1]
    assert len(ci_upper) == X.shape[1]
    assert np.all(ci_lower <= boot.mean_importance_)
    assert np.all(ci_upper >= boot.mean_importance_)


def test_bootstrap_get_feature_importance(small_classification_data):
    """Test getting feature importance details."""
    X, y = small_classification_data
    
    boot = BootstrapEstimator(n_bootstrap=10, random_state=42, verbose=False)
    boot.fit(
        RandomForestClassifier,
        X, y,
        model_params={'n_estimators': 5, 'random_state': 42}
    )
    
    info = boot.get_feature_importance(0)
    
    assert 'name' in info
    assert 'mean' in info
    assert 'std' in info
    assert 'ci_lower' in info
    assert 'ci_upper' in info
    assert 'samples' in info


def test_bootstrap_save_load(small_classification_data, tmp_path):
    """Test saving and loading bootstrap results."""
    X, y = small_classification_data
    
    boot = BootstrapEstimator(n_bootstrap=10, random_state=42, verbose=False)
    boot.fit(
        RandomForestClassifier,
        X, y,
        model_params={'n_estimators': 5, 'random_state': 42}
    )
    
    # Save
    save_path = tmp_path / "bootstrap.pkl"
    boot.save(str(save_path))
    
    # Load
    boot_loaded = BootstrapEstimator.load(str(save_path))
    
    assert boot_loaded.is_fitted_
    assert np.allclose(boot_loaded.mean_importance_, boot.mean_importance_)


def test_bootstrap_invalid_params():
    """Test invalid parameters."""
    with pytest.raises(ValueError):
        BootstrapEstimator(n_bootstrap=5)  # Too few
    
    with pytest.raises(ValueError):
        BootstrapEstimator(confidence_level=1.5)  # Out of range
    
    with pytest.raises(ValueError):
        BootstrapEstimator(method='invalid')  # Invalid method


def test_bootstrap_not_fitted_error():
    """Test error when accessing results before fitting."""
    boot = BootstrapEstimator(n_bootstrap=10)
    
    with pytest.raises(ValueError, match="not been fitted"):
        boot.get_confidence_intervals()
