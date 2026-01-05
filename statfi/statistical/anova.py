"""ANOVA analysis for feature importance."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Optional, List, Tuple
import warnings

from ..utils.validators import validate_groups, validate_alpha
from ..utils.logging import get_logger


logger = get_logger(__name__)


class ANOVAResult:
    """
    Container for ANOVA results with rich display.
    
    Parameters
    ----------
    anova_table : DataFrame
        ANOVA table with SS, df, MS, F, and p-value
    effect_sizes : dict
        Effect size measures
    post_hoc : DataFrame or None
        Post-hoc test results
    assumptions : dict
        Results of assumption checks
    group_stats : DataFrame
        Descriptive statistics for each group
    """
    
    def __init__(
        self,
        anova_table: pd.DataFrame,
        effect_sizes: Dict[str, float],
        post_hoc: Optional[pd.DataFrame],
        assumptions: Dict[str, Any],
        group_stats: pd.DataFrame
    ):
        self.anova_table = anova_table
        self.effect_sizes = effect_sizes
        self.post_hoc = post_hoc
        self.assumptions = assumptions
        self.group_stats = group_stats
    
    def summary(self) -> str:
        """
        Print formatted summary.
        
        Returns
        -------
        summary : str
            Formatted summary text
        """
        lines = []
        lines.append("=" * 70)
        lines.append("ANOVA RESULTS")
        lines.append("=" * 70)
        lines.append("")
        
        # ANOVA table
        lines.append("ANOVA Table:")
        lines.append("-" * 70)
        lines.append(self.anova_table.to_string())
        lines.append("")
        
        # Effect sizes
        lines.append("Effect Sizes:")
        lines.append("-" * 70)
        for name, value in self.effect_sizes.items():
            lines.append(f"{name}: {value:.4f}")
        lines.append("")
        
        # Group statistics
        lines.append("Group Statistics:")
        lines.append("-" * 70)
        lines.append(self.group_stats.to_string())
        lines.append("")
        
        # Post-hoc results
        if self.post_hoc is not None:
            lines.append("Post-hoc Tests:")
            lines.append("-" * 70)
            lines.append(self.post_hoc.to_string())
            lines.append("")
        
        # Assumptions
        lines.append("Assumption Checks:")
        lines.append("-" * 70)
        for name, result in self.assumptions.items():
            if isinstance(result, dict):
                lines.append(f"{name}:")
                for k, v in result.items():
                    lines.append(f"  {k}: {v}")
            else:
                lines.append(f"{name}: {result}")
        lines.append("")
        
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        return self.summary()
    
    def to_latex(self) -> str:
        """
        Export ANOVA table to LaTeX.
        
        Returns
        -------
        latex : str
            LaTeX formatted table
        """
        return self.anova_table.to_latex(float_format="%.4f")
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Export to pandas DataFrame.
        
        Returns
        -------
        df : DataFrame
            ANOVA table as DataFrame
        """
        return self.anova_table.copy()


class ANOVAAnalysis:
    """
    Comprehensive ANOVA analysis for feature importance.
    
    Parameters
    ----------
    alpha : float, default=0.05
        Significance level
    post_hoc : str, default='tukey'
        Post-hoc test method: 'tukey', 'bonferroni', 'scheffe', 'none'
        
    Examples
    --------
    >>> from statfi.statistical import ANOVAAnalysis
    >>> anova = ANOVAAnalysis(alpha=0.05)
    >>> groups = {'group1': [0, 1, 2], 'group2': [3, 4], 'group3': [5, 6, 7]}
    >>> result = anova.one_way(bootstrap_samples, groups)
    >>> print(result.summary())
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        post_hoc: str = 'tukey'
    ):
        validate_alpha(alpha)
        
        valid_post_hoc = ['tukey', 'bonferroni', 'scheffe', 'none']
        if post_hoc not in valid_post_hoc:
            raise ValueError(
                f"post_hoc must be one of {valid_post_hoc}, got '{post_hoc}'"
            )
        
        self.alpha = alpha
        self.post_hoc = post_hoc
    
    def one_way(
        self,
        bootstrap_samples: np.ndarray,
        groups: Dict[str, List[int]]
    ) -> ANOVAResult:
        """
        One-way ANOVA.
        
        Tests whether feature importance differs across groups.
        
        Parameters
        ----------
        bootstrap_samples : ndarray, shape (n_bootstrap, n_features)
            Bootstrap importance samples
        groups : dict
            Dictionary mapping group names to feature indices
            Example: {'group1': [0, 1, 2], 'group2': [3, 4, 5]}
            
        Returns
        -------
        result : ANOVAResult
            Comprehensive ANOVA results
        """
        logger.info(f"Running one-way ANOVA with {len(groups)} groups")
        
        # Validate groups
        n_features = bootstrap_samples.shape[1]
        groups = validate_groups(groups, n_features)
        
        # Prepare data
        group_data = []
        group_labels = []
        
        for group_name, feature_indices in groups.items():
            for feature_idx in feature_indices:
                importance_values = bootstrap_samples[:, feature_idx]
                group_data.extend(importance_values)
                group_labels.extend([group_name] * len(importance_values))
        
        group_data = np.array(group_data)
        group_labels = np.array(group_labels)
        
        # Perform one-way ANOVA
        unique_groups = list(groups.keys())
        group_samples = [group_data[group_labels == g] for g in unique_groups]
        
        f_statistic, p_value = stats.f_oneway(*group_samples)
        
        # Compute sums of squares
        grand_mean = np.mean(group_data)
        n_total = len(group_data)
        k = len(unique_groups)
        
        # Between-group sum of squares
        ss_between = sum(
            len(samples) * (np.mean(samples) - grand_mean) ** 2
            for samples in group_samples
        )
        
        # Within-group sum of squares
        ss_within = sum(
            np.sum((samples - np.mean(samples)) ** 2)
            for samples in group_samples
        )
        
        # Total sum of squares
        ss_total = np.sum((group_data - grand_mean) ** 2)
        
        # Degrees of freedom
        df_between = k - 1
        df_within = n_total - k
        df_total = n_total - 1
        
        # Mean squares
        ms_between = ss_between / df_between
        ms_within = ss_within / df_within
        
        # Create ANOVA table
        anova_table = pd.DataFrame({
            'Sum of Squares': [ss_between, ss_within, ss_total],
            'df': [df_between, df_within, df_total],
            'Mean Square': [ms_between, ms_within, np.nan],
            'F': [f_statistic, np.nan, np.nan],
            'p-value': [p_value, np.nan, np.nan]
        }, index=['Between Groups', 'Within Groups', 'Total'])
        
        # Effect sizes
        eta_squared = ss_between / ss_total
        omega_squared = (ss_between - df_between * ms_within) / (ss_total + ms_within)
        
        effect_sizes = {
            'eta_squared': eta_squared,
            'omega_squared': omega_squared
        }
        
        # Group statistics
        group_stats_data = []
        for group_name in unique_groups:
            samples = group_data[group_labels == group_name]
            group_stats_data.append({
                'Group': group_name,
                'N': len(samples),
                'Mean': np.mean(samples),
                'Std': np.std(samples, ddof=1),
                'Min': np.min(samples),
                'Max': np.max(samples)
            })
        
        group_stats = pd.DataFrame(group_stats_data)
        
        # Post-hoc tests
        post_hoc_results = None
        if p_value < self.alpha and self.post_hoc != 'none':
            post_hoc_results = self._run_post_hoc(
                group_samples,
                unique_groups,
                ms_within,
                df_within
            )
        
        # Check assumptions
        assumptions = self.check_assumptions(group_data, group_labels, unique_groups)
        
        result = ANOVAResult(
            anova_table=anova_table,
            effect_sizes=effect_sizes,
            post_hoc=post_hoc_results,
            assumptions=assumptions,
            group_stats=group_stats
        )
        
        logger.info(f"ANOVA completed: F={f_statistic:.4f}, p={p_value:.4f}")
        
        return result
    
    def _run_post_hoc(
        self,
        group_samples: List[np.ndarray],
        group_names: List[str],
        ms_within: float,
        df_within: int
    ) -> pd.DataFrame:
        """Run post-hoc pairwise comparisons."""
        n_groups = len(group_samples)
        comparisons = []
        
        for i in range(n_groups):
            for j in range(i + 1, n_groups):
                group_i = group_samples[i]
                group_j = group_samples[j]
                
                # Mean difference
                mean_diff = np.mean(group_i) - np.mean(group_j)
                
                if self.post_hoc == 'tukey':
                    # Tukey HSD
                    n_i = len(group_i)
                    n_j = len(group_j)
                    se = np.sqrt(ms_within * (1/n_i + 1/n_j))
                    q_statistic = abs(mean_diff) / se
                    
                    # Approximate p-value using studentized range distribution
                    # For simplicity, use t-distribution approximation
                    t_stat = q_statistic / np.sqrt(2)
                    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df_within))
                    
                elif self.post_hoc == 'bonferroni':
                    # Bonferroni correction
                    t_stat, p_value = stats.ttest_ind(group_i, group_j)
                    n_comparisons = n_groups * (n_groups - 1) / 2
                    p_value = min(p_value * n_comparisons, 1.0)
                    
                elif self.post_hoc == 'scheffe':
                    # Scheffe's method
                    n_i = len(group_i)
                    n_j = len(group_j)
                    se = np.sqrt(ms_within * (1/n_i + 1/n_j))
                    f_stat = (mean_diff / se) ** 2
                    p_value = 1 - stats.f.cdf(f_stat / (n_groups - 1), n_groups - 1, df_within)
                
                comparisons.append({
                    'Group 1': group_names[i],
                    'Group 2': group_names[j],
                    'Mean Difference': mean_diff,
                    'p-value': p_value,
                    'Significant': p_value < self.alpha
                })
        
        return pd.DataFrame(comparisons)
    
    def check_assumptions(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        groups: List[str]
    ) -> Dict[str, Any]:
        """
        Check ANOVA assumptions.
        
        Parameters
        ----------
        data : ndarray
            All data values
        labels : ndarray
            Group labels for each value
        groups : list
            List of group names
            
        Returns
        -------
        assumptions : dict
            Results of assumption checks:
            - normality: Shapiro-Wilk test results
            - homogeneity: Levene's test results
            - independence: checks and warnings
        """
        assumptions = {}
        
        # 1. Normality (per group)
        normality_results = {}
        for group in groups:
            group_data = data[labels == group]
            
            if len(group_data) >= 3:
                stat, p_value = stats.shapiro(group_data)
                normality_results[group] = {
                    'statistic': float(stat),
                    'p_value': float(p_value),
                    'normal': bool(p_value >= 0.05)
                }
            else:
                normality_results[group] = {
                    'statistic': None,
                    'p_value': None,
                    'normal': None,
                    'note': 'Too few samples for test'
                }
        
        assumptions['normality'] = normality_results
        
        # 2. Homogeneity of variance (Levene's test)
        group_samples = [data[labels == g] for g in groups]
        stat, p_value = stats.levene(*group_samples)
        
        assumptions['homogeneity'] = {
            'test': 'Levene',
            'statistic': float(stat),
            'p_value': float(p_value),
            'homogeneous': bool(p_value >= 0.05)
        }
        
        # 3. Independence
        # For bootstrap samples, independence is generally satisfied
        assumptions['independence'] = {
            'assumed': True,
            'note': 'Independence assumed based on bootstrap sampling'
        }
        
        # Warnings
        violations = []
        
        # Check normality violations
        non_normal_groups = [
            group for group, result in normality_results.items()
            if result.get('normal') is False
        ]
        if non_normal_groups:
            violations.append(
                f"Normality violated for groups: {', '.join(non_normal_groups)}. "
                "Consider non-parametric alternative (Kruskal-Wallis test)."
            )
        
        # Check homogeneity violation
        if not assumptions['homogeneity']['homogeneous']:
            violations.append(
                "Homogeneity of variance violated. "
                "Consider Welch's ANOVA or non-parametric alternative."
            )
        
        assumptions['violations'] = violations
        assumptions['all_satisfied'] = len(violations) == 0
        
        if violations:
            for violation in violations:
                logger.warning(f"ANOVA assumption violation: {violation}")
        
        return assumptions
    
    def two_way(
        self,
        bootstrap_samples: np.ndarray,
        factor1_groups: Dict[str, List[int]],
        factor2_groups: Dict[str, List[int]]
    ) -> ANOVAResult:
        """
        Two-way ANOVA with interaction.
        
        Parameters
        ----------
        bootstrap_samples : ndarray
            Bootstrap importance samples
        factor1_groups : dict
            Groups for first factor
        factor2_groups : dict
            Groups for second factor
            
        Returns
        -------
        result : ANOVAResult
            ANOVA results
        """
        warnings.warn(
            "Two-way ANOVA is not fully implemented. "
            "Using one-way ANOVA on factor 1.",
            UserWarning
        )
        
        # Placeholder - full implementation would require factorial design handling
        return self.one_way(bootstrap_samples, factor1_groups)
    
    def repeated_measures(
        self,
        bootstrap_samples: np.ndarray,
        within_factor: Dict[str, List[int]]
    ) -> ANOVAResult:
        """
        Repeated measures ANOVA.
        
        Parameters
        ----------
        bootstrap_samples : ndarray
            Bootstrap importance samples
        within_factor : dict
            Within-subject factor groups
            
        Returns
        -------
        result : ANOVAResult
            ANOVA results
        """
        warnings.warn(
            "Repeated measures ANOVA is not fully implemented. "
            "Using standard one-way ANOVA.",
            UserWarning
        )
        
        # Placeholder - full implementation would require sphericity testing
        return self.one_way(bootstrap_samples, within_factor)
