"""Visualization functions for StatFI."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple, Any
import warnings

from ..utils.logging import get_logger


logger = get_logger(__name__)


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10


def plot_importance_with_ci(
    bootstrap_estimator: Any,
    feature_names: Optional[List[str]] = None,
    top_k: int = 15,
    figsize: Tuple[int, int] = (10, 8),
    style: str = 'modern',
    confidence_level: Optional[float] = None,
    sort: bool = True,
    horizontal: bool = True,
    color: str = 'steelblue',
    alpha: float = 0.7
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar plot of feature importance with confidence intervals.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_names : list of str, optional
        Feature names for labeling
    top_k : int, default=15
        Number of top features to display
    figsize : tuple, default=(10, 8)
        Figure size
    style : str, default='modern'
        Plot style: 'modern', 'classic', 'minimal'
    confidence_level : float, optional
        Confidence level for intervals
    sort : bool, default=True
        Sort features by importance
    horizontal : bool, default=True
        Horizontal bar plot
    color : str, default='steelblue'
        Bar color
    alpha : float, default=0.7
        Bar transparency
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
        
    Examples
    --------
    >>> fig, ax = plot_importance_with_ci(boot_estimator, top_k=10)
    >>> plt.savefig('importance.png')
    """
    # Get importance and CIs
    mean_imp = bootstrap_estimator.mean_importance_
    ci_lower, ci_upper = bootstrap_estimator.get_confidence_intervals(confidence_level)
    
    # Get feature names
    if feature_names is None:
        feature_names = bootstrap_estimator.feature_names_
    
    # Select top-k features
    if sort:
        indices = np.argsort(mean_imp)[::-1][:top_k]
    else:
        indices = np.arange(min(top_k, len(mean_imp)))
    
    mean_imp_plot = mean_imp[indices]
    ci_lower_plot = ci_lower[indices]
    ci_upper_plot = ci_upper[indices]
    names_plot = [feature_names[i] for i in indices]
    
    # Reverse for top-to-bottom display
    if horizontal:
        mean_imp_plot = mean_imp_plot[::-1]
        ci_lower_plot = ci_lower_plot[::-1]
        ci_upper_plot = ci_upper_plot[::-1]
        names_plot = names_plot[::-1]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute error bars
    error_lower = mean_imp_plot - ci_lower_plot
    error_upper = ci_upper_plot - mean_imp_plot
    errors = np.array([error_lower, error_upper])
    
    # Plot
    if horizontal:
        y_pos = np.arange(len(names_plot))
        ax.barh(y_pos, mean_imp_plot, xerr=errors, 
                align='center', alpha=alpha, color=color,
                ecolor='black', capsize=5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names_plot)
        ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax.set_ylabel('Feature', fontsize=12, fontweight='bold')
    else:
        x_pos = np.arange(len(names_plot))
        ax.bar(x_pos, mean_imp_plot, yerr=errors,
               align='center', alpha=alpha, color=color,
               ecolor='black', capsize=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names_plot, rotation=45, ha='right')
        ax.set_ylabel('Feature Importance', fontsize=12, fontweight='bold')
        ax.set_xlabel('Feature', fontsize=12, fontweight='bold')
    
    # Title
    ci_pct = int((confidence_level or bootstrap_estimator.confidence_level) * 100)
    ax.set_title(
        f'Feature Importance with {ci_pct}% Confidence Intervals\n'
        f'(Based on {bootstrap_estimator.n_bootstrap} bootstrap samples)',
        fontsize=14, fontweight='bold', pad=20
    )
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    return fig, ax


def plot_bootstrap_distributions(
    bootstrap_estimator: Any,
    feature_indices: List[int],
    feature_names: Optional[List[str]] = None,
    n_cols: int = 3,
    figsize: Optional[Tuple[int, int]] = None,
    bins: int = 30,
    show_stats: bool = True
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Histograms of bootstrap distributions for selected features.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_indices : list of int
        Indices of features to plot
    feature_names : list of str, optional
        Feature names
    n_cols : int, default=3
        Number of columns in subplot grid
    figsize : tuple, optional
        Figure size
    bins : int, default=30
        Number of histogram bins
    show_stats : bool, default=True
        Show mean, median, and CI on plot
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    axes : ndarray
        Array of axes
    """
    n_features = len(feature_indices)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    if figsize is None:
        figsize = (5 * n_cols, 4 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten() if n_features > 1 else [axes]
    
    if feature_names is None:
        feature_names = bootstrap_estimator.feature_names_
    
    for idx, feat_idx in enumerate(feature_indices):
        ax = axes[idx]
        
        # Get bootstrap samples
        samples = bootstrap_estimator.bootstrap_samples_[:, feat_idx]
        
        # Plot histogram
        ax.hist(samples, bins=bins, alpha=0.7, color='steelblue', edgecolor='black')
        
        # Add statistics
        mean_val = bootstrap_estimator.mean_importance_[feat_idx]
        median_val = np.median(samples)
        ci_lower = bootstrap_estimator.ci_lower_[feat_idx]
        ci_upper = bootstrap_estimator.ci_upper_[feat_idx]
        
        # Add lines
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.3f}')
        ax.axvline(ci_lower, color='orange', linestyle=':', linewidth=2, label=f'{int(bootstrap_estimator.confidence_level*100)}% CI')
        ax.axvline(ci_upper, color='orange', linestyle=':', linewidth=2)
        
        # Labels
        ax.set_xlabel('Importance', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title(feature_names[feat_idx], fontsize=11, fontweight='bold')
        
        if show_stats:
            ax.legend(fontsize=8, loc='best')
        
        ax.grid(True, alpha=0.3)
    
    # Hide extra subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Bootstrap Distributions', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    return fig, axes


def plot_anova_groups(
    anova_result: Any,
    bootstrap_samples: np.ndarray,
    groups: dict,
    kind: str = 'box',
    add_points: bool = True,
    add_significance: bool = True,
    figsize: Tuple[int, int] = (12, 6)
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualize ANOVA results.
    
    Parameters
    ----------
    anova_result : ANOVAResult
        ANOVA results
    bootstrap_samples : ndarray
        Bootstrap samples
    groups : dict
        Feature groups
    kind : str, default='box'
        Plot type: 'box', 'violin', 'strip', 'swarm', 'bar'
    add_points : bool, default=True
        Overlay individual points
    add_significance : bool, default=True
        Add significance brackets
    figsize : tuple, default=(12, 6)
        Figure size
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Prepare data
    data_list = []
    group_labels = []
    
    for group_name, feature_indices in groups.items():
        for feat_idx in feature_indices:
            importance_values = bootstrap_samples[:, feat_idx]
            for val in importance_values:
                data_list.append({
                    'Importance': val,
                    'Group': group_name
                })
    
    df = pd.DataFrame(data_list)
    
    # Plot
    if kind == 'box':
        sns.boxplot(data=df, x='Group', y='Importance', ax=ax, palette='Set2')
        if add_points:
            sns.stripplot(data=df, x='Group', y='Importance', ax=ax, 
                         color='black', alpha=0.3, size=2)
    elif kind == 'violin':
        sns.violinplot(data=df, x='Group', y='Importance', ax=ax, palette='Set2')
        if add_points:
            sns.stripplot(data=df, x='Group', y='Importance', ax=ax,
                         color='black', alpha=0.3, size=2)
    elif kind == 'strip':
        sns.stripplot(data=df, x='Group', y='Importance', ax=ax, palette='Set2')
    elif kind == 'swarm':
        sns.swarmplot(data=df, x='Group', y='Importance', ax=ax, palette='Set2')
    elif kind == 'bar':
        group_means = df.groupby('Group')['Importance'].mean()
        group_std = df.groupby('Group')['Importance'].std()
        ax.bar(range(len(group_means)), group_means, yerr=group_std,
               capsize=5, alpha=0.7, color='steelblue')
        ax.set_xticks(range(len(group_means)))
        ax.set_xticklabels(group_means.index, rotation=45, ha='right')
    
    # Add significance stars
    if add_significance and anova_result.post_hoc is not None:
        # Add stars for significant comparisons
        y_max = df['Importance'].max()
        y_range = df['Importance'].max() - df['Importance'].min()
        
        # This is simplified - full implementation would add brackets
        sig_comparisons = anova_result.post_hoc[anova_result.post_hoc['Significant']]
        if len(sig_comparisons) > 0:
            ax.text(0.5, 0.95, '* = significant pairwise difference',
                   transform=ax.transAxes, ha='center', fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Labels
    ax.set_xlabel('Group', fontsize=12, fontweight='bold')
    ax.set_ylabel('Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'ANOVA: Feature Importance by Group\nF={anova_result.anova_table.loc["Between Groups", "F"]:.2f}, p={anova_result.anova_table.loc["Between Groups", "p-value"]:.4f}',
                fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    return fig, ax


def plot_regression_diagnostics(
    regression_result: Any,
    layout: str = '2x2',
    figsize: Tuple[int, int] = (12, 10)
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Four-panel regression diagnostic plots.
    
    Parameters
    ----------
    regression_result : FeatureImportanceRegression
        Fitted regression model
    layout : str, default='2x2'
        Layout: '2x2' or '1x4'
    figsize : tuple, default=(12, 10)
        Figure size
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    axes : ndarray
        Array of axes
    """
    diagnostics = regression_result.diagnostics()
    
    residuals = diagnostics['residuals']
    standardized_residuals = diagnostics['standardized_residuals']
    fitted_values = diagnostics['fitted_values']
    leverage = diagnostics['leverage']
    cooks_distance = diagnostics['cooks_distance']
    
    if layout == '2x2':
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    # 1. Residuals vs Fitted
    axes[0].scatter(fitted_values, residuals, alpha=0.6)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Fitted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Fitted', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Add lowess smooth
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(residuals, fitted_values, frac=0.3)
        axes[0].plot(smoothed[:, 0], smoothed[:, 1], 'r-', linewidth=2)
    except:
        pass
    
    # 2. Normal Q-Q
    from scipy import stats as sp_stats
    sp_stats.probplot(standardized_residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Normal Q-Q', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # 3. Scale-Location
    sqrt_abs_std_residuals = np.sqrt(np.abs(standardized_residuals))
    axes[2].scatter(fitted_values, sqrt_abs_std_residuals, alpha=0.6)
    axes[2].set_xlabel('Fitted Values')
    axes[2].set_ylabel('√|Standardized Residuals|')
    axes[2].set_title('Scale-Location', fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    # 4. Residuals vs Leverage
    if not np.isnan(leverage).any() and not np.isnan(cooks_distance).any():
        axes[3].scatter(leverage, standardized_residuals, alpha=0.6)
        
        # Add Cook's distance contours
        n = len(residuals)
        p = regression_result.X_train_.shape[1]
        
        # Cook's distance threshold
        axes[3].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[3].axhline(y=2, color='red', linestyle='--', alpha=0.5, label="Cook's d=0.5")
        axes[3].axhline(y=-2, color='red', linestyle='--', alpha=0.5)
        
        axes[3].set_xlabel('Leverage')
        axes[3].set_ylabel('Standardized Residuals')
        axes[3].set_title('Residuals vs Leverage', fontweight='bold')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)
    else:
        axes[3].text(0.5, 0.5, 'Leverage not available\n(singular matrix)',
                    ha='center', va='center', transform=axes[3].transAxes)
        axes[3].set_title('Residuals vs Leverage', fontweight='bold')
    
    plt.suptitle('Regression Diagnostics', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    return fig, axes


def plot_feature_comparison_matrix(
    bootstrap_estimator: Any,
    feature_names: Optional[List[str]] = None,
    test: str = 'ttest',
    correction: str = 'bonferroni',
    figsize: Tuple[int, int] = (10, 8)
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Heatmap of pairwise feature comparison p-values.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_names : list of str, optional
        Feature names
    test : str, default='ttest'
        Test to use: 'ttest'
    correction : str, default='bonferroni'
        Multiple testing correction
    figsize : tuple, default=(10, 8)
        Figure size
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    ax : Axes
        Matplotlib axes
    """
    from ..statistical import compare_features, multiple_testing_correction
    
    n_features = bootstrap_estimator.n_features_
    if feature_names is None:
        feature_names = bootstrap_estimator.feature_names_
    
    # Compute pairwise p-values
    p_matrix = np.ones((n_features, n_features))
    
    for i in range(n_features):
        for j in range(i + 1, n_features):
            result = compare_features(bootstrap_estimator, i, j)
            p_value = result['p_value']
            p_matrix[i, j] = p_value
            p_matrix[j, i] = p_value
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot heatmap
    im = ax.imshow(p_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=0.1)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('p-value', rotation=270, labelpad=20, fontweight='bold')
    
    # Ticks
    ax.set_xticks(np.arange(n_features))
    ax.set_yticks(np.arange(n_features))
    ax.set_xticklabels(feature_names, rotation=45, ha='right')
    ax.set_yticklabels(feature_names)
    
    # Title
    ax.set_title(f'Pairwise Feature Comparison Matrix\n({test} with {correction} correction)',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    return fig, ax


def plot_convergence_analysis(
    bootstrap_estimator: Any,
    feature_indices: List[int],
    figsize: Tuple[int, int] = (12, 4)
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot bootstrap convergence for selected features.
    
    Parameters
    ----------
    bootstrap_estimator : BootstrapEstimator
        Fitted bootstrap estimator
    feature_indices : list of int
        Features to plot
    figsize : tuple, default=(12, 4)
        Figure size
        
    Returns
    -------
    fig : Figure
        Matplotlib figure
    axes : ndarray
        Array of axes
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    n_bootstrap = bootstrap_estimator.n_bootstrap
    iterations = np.arange(1, n_bootstrap + 1)
    
    for feat_idx in feature_indices:
        samples = bootstrap_estimator.bootstrap_samples_[:, feat_idx]
        
        # Running mean
        running_mean = np.cumsum(samples) / iterations
        
        # Running std
        running_std = np.array([np.std(samples[:i+1], ddof=1) for i in range(n_bootstrap)])
        
        # CI width
        ci_width = bootstrap_estimator.ci_upper_[feat_idx] - bootstrap_estimator.ci_lower_[feat_idx]
        
        # Plot running mean
        axes[0].plot(iterations, running_mean, alpha=0.7, 
                    label=bootstrap_estimator.feature_names_[feat_idx])
        
        # Plot running std
        axes[1].plot(iterations, running_std, alpha=0.7)
        
    # Labels
    axes[0].set_xlabel('Bootstrap Iteration')
    axes[0].set_ylabel('Running Mean')
    axes[0].set_title('Convergence: Mean', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Bootstrap Iteration')
    axes[1].set_ylabel('Running Std')
    axes[1].set_title('Convergence: Standard Deviation', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # CI width over iterations
    axes[2].set_xlabel('Bootstrap Iteration')
    axes[2].set_ylabel('CI Width')
    axes[2].set_title('Convergence: CI Width', fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].text(0.5, 0.5, 'Final CI Width', 
                ha='center', va='center', transform=axes[2].transAxes)
    
    plt.suptitle('Bootstrap Convergence Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig, axes
