"""Configuration classes for StatFI."""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class BootstrapConfig:
    """
    Configuration for bootstrap estimation.
    
    Attributes
    ----------
    n_bootstrap : int
        Number of bootstrap samples
    method : str
        Bootstrap method: 'nonparametric', 'parametric', 'stratified'
    confidence_level : float
        Confidence level for intervals
    ci_method : str
        CI construction method: 'percentile', 'normal', 'bca'
    n_jobs : int
        Number of parallel jobs
    random_state : int or None
        Random seed
    cache_dir : str or None
        Directory for caching
    verbose : bool
        Show progress bars
    convergence_check : bool
        Check for convergence
    convergence_window : int
        Window size for convergence check
    convergence_tolerance : float
        Tolerance for convergence
    """
    n_bootstrap: int = 1000
    method: str = 'nonparametric'
    confidence_level: float = 0.95
    ci_method: str = 'percentile'
    n_jobs: int = -1
    random_state: Optional[int] = None
    cache_dir: Optional[str] = None
    verbose: bool = True
    convergence_check: bool = False
    convergence_window: int = 100
    convergence_tolerance: float = 0.01


@dataclass
class ImportanceConfig:
    """
    Configuration for importance computation.
    
    Attributes
    ----------
    method : str
        Importance method: 'auto', 'shap', 'lime', 'permutation', 'integrated_gradients'
    method_params : dict
        Method-specific parameters
    aggregate_method : str
        How to aggregate instance-level importance: 'mean', 'median', 'max'
    use_absolute : bool
        Use absolute importance values
    batch_size : int or None
        Batch size for processing
    """
    method: str = 'auto'
    method_params: Dict[str, Any] = field(default_factory=dict)
    aggregate_method: str = 'mean'
    use_absolute: bool = True
    batch_size: Optional[int] = None


@dataclass
class StatisticalConfig:
    """
    Configuration for statistical tests.
    
    Attributes
    ----------
    alpha : float
        Significance level
    alternative : str
        Alternative hypothesis: 'two-sided', 'greater', 'less'
    correction_method : str or None
        Multiple testing correction: 'bonferroni', 'fdr_bh', None
    min_effect_size : float
        Minimum effect size to consider
    """
    alpha: float = 0.05
    alternative: str = 'two-sided'
    correction_method: Optional[str] = 'bonferroni'
    min_effect_size: float = 0.0
