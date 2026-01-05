"""Tests for hypothesis testing module."""

import pytest
import numpy as np

from statfi.statistical import (
    OneSampleTTest,
    PairedTTest,
    FTest,
    test_feature_significance,
    compare_features,
    compute_effect_size
)


def test_one_sample_ttest(bootstrap_samples):
    """Test one-sample t-test."""
    test = OneSampleTTest(alpha=0.05)
    result = test.test(bootstrap_samples, feature_idx=0, null_value=0.0)
    
    assert 'statistic' in result
    assert 'p_value' in result
    assert 'confidence_interval' in result
    assert 'effect_size' in result
    assert 'significant' in result
    assert 'interpretation' in result


def test_paired_ttest(bootstrap_samples):
    """Test paired t-test."""
    test = PairedTTest(alpha=0.05)
    result = test.test(bootstrap_samples, feature_i=0, feature_j=1)
    
    assert 'statistic' in result
    assert 'p_value' in result
    assert 'mean_difference' in result
    assert 'effect_size' in result
    assert 'significant' in result


def test_f_test_variance(bootstrap_samples):
    """Test F-test for variance."""
    test = FTest(alpha=0.05)
    sample1 = bootstrap_samples[:, 0]
    sample2 = bootstrap_samples[:, 1]
    
    result = test.test_variance(sample1, sample2)
    
    assert 'statistic' in result
    assert 'p_value' in result
    assert 'var1' in result
    assert 'var2' in result
    assert 'significant' in result


def test_compute_effect_size():
    """Test effect size computation."""
    np.random.seed(42)
    sample1 = np.random.randn(100)
    sample2 = np.random.randn(100) + 0.5  # Add effect
    
    # Cohen's d
    d = compute_effect_size(sample1, sample2, method='cohens_d')
    assert isinstance(d, float)
    assert d < 0  # sample1 < sample2
    
    # Hedges' g
    g = compute_effect_size(sample1, sample2, method='hedges_g')
    assert isinstance(g, float)


def test_effect_size_interpretation():
    """Test effect size interpretation."""
    test = OneSampleTTest()
    
    assert test._interpret_effect_size(0.1) == "negligible"
    assert test._interpret_effect_size(0.3) == "small"
    assert test._interpret_effect_size(0.6) == "medium"
    assert test._interpret_effect_size(0.9) == "large"


def test_invalid_alpha():
    """Test invalid alpha values."""
    with pytest.raises(ValueError):
        OneSampleTTest(alpha=-0.1)
    
    with pytest.raises(ValueError):
        OneSampleTTest(alpha=1.5)


def test_alternative_hypothesis():
    """Test alternative hypothesis specification."""
    test = OneSampleTTest(alternative='greater')
    assert test.alternative == 'greater'
    
    test = OneSampleTTest(alternative='less')
    assert test.alternative == 'less'
    
    with pytest.raises(ValueError):
        OneSampleTTest(alternative='invalid')
