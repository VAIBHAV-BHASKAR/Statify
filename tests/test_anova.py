"""Tests for ANOVA module."""

import pytest
import numpy as np

from statfi.statistical import ANOVAAnalysis, ANOVAResult


def test_anova_analysis_init():
    """Test ANOVA initialization."""
    anova = ANOVAAnalysis(alpha=0.05, post_hoc='tukey')
    
    assert anova.alpha == 0.05
    assert anova.post_hoc == 'tukey'


def test_anova_one_way(bootstrap_samples):
    """Test one-way ANOVA."""
    groups = {
        'group1': [0, 1, 2],
        'group2': [3, 4],
        'group3': [5, 6, 7, 8, 9]
    }
    
    anova = ANOVAAnalysis(alpha=0.05, post_hoc='tukey')
    result = anova.one_way(bootstrap_samples, groups)
    
    assert isinstance(result, ANOVAResult)
    assert result.anova_table is not None
    assert 'Between Groups' in result.anova_table.index
    assert 'Within Groups' in result.anova_table.index


def test_anova_effect_sizes(bootstrap_samples):
    """Test effect size computation."""
    groups = {
        'group1': [0, 1],
        'group2': [2, 3],
        'group3': [4, 5]
    }
    
    anova = ANOVAAnalysis()
    result = anova.one_way(bootstrap_samples, groups)
    
    assert 'eta_squared' in result.effect_sizes
    assert 'omega_squared' in result.effect_sizes
    assert 0 <= result.effect_sizes['eta_squared'] <= 1


def test_anova_post_hoc(bootstrap_samples):
    """Test post-hoc tests."""
    groups = {
        'group1': [0, 1],
        'group2': [2, 3],
        'group3': [4, 5]
    }
    
    anova = ANOVAAnalysis(post_hoc='tukey')
    result = anova.one_way(bootstrap_samples, groups)
    
    # Post-hoc only if significant
    if result.anova_table.loc['Between Groups', 'p-value'] < 0.05:
        assert result.post_hoc is not None


def test_anova_assumptions(bootstrap_samples):
    """Test assumption checking."""
    groups = {
        'group1': [0, 1],
        'group2': [2, 3]
    }
    
    anova = ANOVAAnalysis()
    result = anova.one_way(bootstrap_samples, groups)
    
    assert 'normality' in result.assumptions
    assert 'homogeneity' in result.assumptions
    assert 'independence' in result.assumptions


def test_anova_summary(bootstrap_samples):
    """Test ANOVA summary output."""
    groups = {
        'group1': [0, 1],
        'group2': [2, 3]
    }
    
    anova = ANOVAAnalysis()
    result = anova.one_way(bootstrap_samples, groups)
    
    summary = result.summary()
    assert isinstance(summary, str)
    assert 'ANOVA' in summary


def test_anova_to_latex(bootstrap_samples):
    """Test LaTeX export."""
    groups = {
        'group1': [0, 1],
        'group2': [2, 3]
    }
    
    anova = ANOVAAnalysis()
    result = anova.one_way(bootstrap_samples, groups)
    
    latex = result.to_latex()
    assert isinstance(latex, str)
    assert '\\begin{tabular}' in latex


def test_anova_invalid_groups(bootstrap_samples):
    """Test invalid group specifications."""
    anova = ANOVAAnalysis()
    
    # Single group
    with pytest.raises(ValueError):
        anova.one_way(bootstrap_samples, {'group1': [0, 1]})
    
    # Invalid indices
    with pytest.raises(ValueError):
        anova.one_way(bootstrap_samples, {
            'group1': [0, 1],
            'group2': [100, 200]  # Out of range
        })


def test_anova_invalid_post_hoc():
    """Test invalid post-hoc method."""
    with pytest.raises(ValueError):
        ANOVAAnalysis(post_hoc='invalid_method')
