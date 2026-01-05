"""Visualization modules for StatFI."""

from .plots import (
    plot_importance_with_ci,
    plot_bootstrap_distributions,
    plot_anova_groups,
    plot_regression_diagnostics,
    plot_feature_comparison_matrix,
    plot_convergence_analysis
)

__all__ = [
    'plot_importance_with_ci',
    'plot_bootstrap_distributions',
    'plot_anova_groups',
    'plot_regression_diagnostics',
    'plot_feature_comparison_matrix',
    'plot_convergence_analysis',
]
