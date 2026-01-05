# Design Document: Advanced Feature Importance

## Overview

This design extends StatFI with three novel research capabilities that form a unified "Robust Feature Importance" (RFI) framework:

1. **Shift Detection Module** - Detects temporal and distributional changes in feature importance
2. **Consensus Module** - Aggregates importance across model architectures using meta-analysis
3. **Adaptive Sampling Module** - Achieves target precision with minimal bootstrap iterations

These modules integrate with the existing `BootstrapEstimator` and `StatFI` classes, reusing infrastructure for parallelization, caching, and visualization.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         StatFI (Extended)                        │
│  ┌─────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │ detect_     │  │ consensus_       │  │ fit_adaptive()    │  │
│  │ shift()     │  │ importance()     │  │                   │  │
│  └──────┬──────┘  └────────┬─────────┘  └─────────┬─────────┘  │
└─────────┼──────────────────┼──────────────────────┼─────────────┘
          │                  │                      │
          ▼                  ▼                      ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────────────┐
│ ShiftDetector   │ │ ConsensusAggr.  │ │ AdaptiveBootstrap       │
│                 │ │                 │ │                         │
│ - temporal_     │ │ - fit_models()  │ │ - sequential_sample()   │
│   shift()       │ │ - meta_analyze()│ │ - check_convergence()   │
│ - group_shift() │ │ - heterogeneity │ │ - allocate_samples()    │
│ - drift_score() │ │ - consensus_    │ │                         │
│                 │ │   rank()        │ │                         │
└────────┬────────┘ └────────┬────────┘ └────────────┬────────────┘
         │                   │                       │
         └───────────────────┼───────────────────────┘
                             ▼
              ┌──────────────────────────┐
              │   BootstrapEstimator     │
              │   (existing core)        │
              └──────────────────────────┘
```

## Components and Interfaces

### 1. ShiftDetector

Detects changes in feature importance across time or subpopulations.

```python
class ShiftDetector:
    """
    Detect temporal and distributional shifts in feature importance.
    
    Parameters
    ----------
    test_method : str, default='ks'
        Statistical test: 'ks' (Kolmogorov-Smirnov), 'permutation', 'mmd'
    alpha : float, default=0.05
        Significance level for drift detection
    correction : str, default='fdr_bh'
        Multiple testing correction method
    n_bootstrap : int, default=500
        Bootstrap samples per window/group
    """
    
    def __init__(
        self,
        test_method: str = 'ks',
        alpha: float = 0.05,
        correction: str = 'fdr_bh',
        n_bootstrap: int = 500,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ): ...
    
    def temporal_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: np.ndarray,
        window_size: Union[int, str] = 'auto',
        step_size: Optional[int] = None,
        model_params: Optional[Dict] = None
    ) -> TemporalShiftResult:
        """
        Detect importance shifts across time windows.
        
        Returns
        -------
        result : TemporalShiftResult
            Contains per-window importance, drift scores, p-values,
            and flagged features with significant drift.
        """
        ...
    
    def group_shift(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        model_params: Optional[Dict] = None
    ) -> GroupShiftResult:
        """
        Detect importance differences across subpopulations.
        
        Returns
        -------
        result : GroupShiftResult
            Contains per-group importance, pairwise comparisons,
            effect sizes, and flagged features.
        """
        ...
    
    def drift_score(
        self,
        dist1: np.ndarray,
        dist2: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute drift score between two importance distributions.
        
        Returns
        -------
        score : float
            Drift magnitude (test statistic)
        p_value : float
            Statistical significance
        """
        ...
```

### 2. ConsensusAggregator

Combines importance from multiple model architectures.

```python
class ConsensusAggregator:
    """
    Aggregate feature importance across multiple model types.
    
    Uses random-effects meta-analysis to combine estimates while
    accounting for between-model heterogeneity.
    
    Parameters
    ----------
    meta_method : str, default='reml'
        Meta-analysis method: 'reml', 'dl' (DerSimonian-Laird), 'pm'
    n_bootstrap : int, default=500
        Bootstrap samples per model
    """
    
    def __init__(
        self,
        meta_method: str = 'reml',
        n_bootstrap: int = 500,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ): ...
    
    def fit(
        self,
        model_classes: List[type],
        X: np.ndarray,
        y: np.ndarray,
        model_params: Optional[List[Dict]] = None,
        importance_method: str = 'shap'
    ) -> 'ConsensusAggregator':
        """
        Fit multiple models and compute consensus importance.
        """
        ...
    
    def consensus_importance(self) -> ConsensusResult:
        """
        Get aggregated importance with uncertainty.
        
        Returns
        -------
        result : ConsensusResult
            Contains:
            - consensus_mean: aggregated importance per feature
            - consensus_ci: confidence intervals
            - heterogeneity: I² statistic per feature
            - model_weights: contribution of each model
            - per_model_importance: individual model results
        """
        ...
    
    def agreement_analysis(self) -> AgreementResult:
        """
        Analyze cross-model agreement on feature importance.
        
        Returns
        -------
        result : AgreementResult
            Contains:
            - rank_correlations: pairwise Spearman correlations
            - consensus_features: features with high agreement
            - controversial_features: features with low agreement
            - agreement_matrix: visualization-ready matrix
        """
        ...
```

### 3. AdaptiveBootstrapEstimator

Efficient bootstrap with adaptive stopping.

```python
class AdaptiveBootstrapEstimator:
    """
    Bootstrap estimation with adaptive sample allocation.
    
    Starts with minimal samples and adds more until target
    precision is achieved or budget is exhausted.
    
    Parameters
    ----------
    target_ci_width : float, default=0.1
        Target confidence interval width (relative to mean)
    min_samples : int, default=50
        Minimum bootstrap samples before checking convergence
    max_samples : int, default=2000
        Maximum bootstrap samples (budget)
    batch_size : int, default=50
        Samples to add per iteration
    allocation : str, default='variance'
        Sample allocation strategy: 'uniform', 'variance'
    """
    
    def __init__(
        self,
        target_ci_width: float = 0.1,
        min_samples: int = 50,
        max_samples: int = 2000,
        batch_size: int = 50,
        allocation: str = 'variance',
        confidence_level: float = 0.95,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ): ...
    
    def fit(
        self,
        model_class: type,
        X: np.ndarray,
        y: np.ndarray,
        importance_method: str = 'shap',
        model_params: Optional[Dict] = None
    ) -> 'AdaptiveBootstrapEstimator':
        """
        Fit with adaptive sampling until convergence.
        """
        ...
    
    def convergence_report(self) -> ConvergenceReport:
        """
        Report on adaptive sampling convergence.
        
        Returns
        -------
        report : ConvergenceReport
            Contains:
            - total_samples: actual samples used
            - samples_per_feature: allocation breakdown
            - converged_features: which features met target
            - iterations: number of batches
            - efficiency_gain: % reduction vs fixed sampling
        """
        ...
```

## Data Models

### Result Classes

```python
@dataclass
class TemporalShiftResult:
    """Results from temporal shift detection."""
    windows: List[Tuple[datetime, datetime]]  # Time window boundaries
    importance_per_window: np.ndarray  # Shape: (n_windows, n_features)
    ci_per_window: np.ndarray  # Shape: (n_windows, n_features, 2)
    drift_scores: np.ndarray  # Shape: (n_windows-1, n_features)
    p_values: np.ndarray  # Shape: (n_windows-1, n_features)
    adjusted_p_values: np.ndarray  # After multiple testing correction
    significant_drift: Dict[str, List[int]]  # feature_name -> window indices
    
    def summary(self) -> str: ...
    def to_dataframe(self) -> pd.DataFrame: ...

@dataclass
class GroupShiftResult:
    """Results from group-based shift detection."""
    groups: List[str]  # Group names
    importance_per_group: Dict[str, np.ndarray]  # group -> importance array
    ci_per_group: Dict[str, np.ndarray]  # group -> CI array
    pairwise_tests: Dict[Tuple[str, str], Dict]  # (g1, g2) -> test results
    omnibus_test: Optional[Dict]  # ANOVA-like test if >2 groups
    effect_sizes: Dict[Tuple[str, str], np.ndarray]  # Pairwise effect sizes
    significant_features: Dict[str, List[Tuple[str, str]]]  # feature -> differing groups
    
    def summary(self) -> str: ...
    def to_dataframe(self) -> pd.DataFrame: ...

@dataclass
class ConsensusResult:
    """Results from multi-model consensus analysis."""
    model_names: List[str]
    consensus_importance: np.ndarray  # Shape: (n_features,)
    consensus_ci: np.ndarray  # Shape: (n_features, 2)
    heterogeneity_i2: np.ndarray  # Shape: (n_features,)
    heterogeneity_q: np.ndarray  # Cochran's Q statistic
    heterogeneity_p: np.ndarray  # P-value for heterogeneity
    model_weights: np.ndarray  # Shape: (n_models, n_features)
    per_model_importance: Dict[str, np.ndarray]
    per_model_ci: Dict[str, np.ndarray]
    high_heterogeneity_warning: List[str]  # Features with I² > 75%
    
    def summary(self) -> str: ...
    def ranking(self) -> pd.DataFrame: ...

@dataclass
class AgreementResult:
    """Results from model agreement analysis."""
    rank_correlations: pd.DataFrame  # Pairwise Spearman correlations
    mean_correlation: float
    consensus_features: List[str]  # High agreement features
    controversial_features: List[str]  # Low agreement features
    stability_scores: np.ndarray  # Per-feature stability
    agreement_matrix: np.ndarray  # For visualization
    
    def summary(self) -> str: ...

@dataclass
class ConvergenceReport:
    """Report on adaptive bootstrap convergence."""
    total_samples: int
    target_samples: int  # What fixed sampling would use
    samples_per_feature: np.ndarray
    converged_features: List[str]
    unconverged_features: List[str]
    iterations: int
    efficiency_gain: float  # Percentage reduction
    convergence_history: List[Dict]  # Per-iteration stats
    
    def summary(self) -> str: ...
```

## Statistical Methods

### Drift Detection

For comparing two importance distributions, we use:

1. **Kolmogorov-Smirnov Test** (default): Non-parametric, tests if distributions differ
   ```
   D = max|F₁(x) - F₂(x)|
   ```

2. **Permutation Test**: More powerful for detecting mean shifts
   ```
   Test statistic: |μ₁ - μ₂|
   Null distribution: Generated by permuting group labels
   ```

3. **Maximum Mean Discrepancy (MMD)**: Kernel-based, detects complex distributional differences
   ```
   MMD²(P,Q) = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]
   ```

### Meta-Analysis for Consensus

We use random-effects meta-analysis:

```
θ̂ᵢ = importance estimate from model i
σᵢ² = within-model variance (from bootstrap)
τ² = between-model variance (heterogeneity)

Consensus estimate: θ̂ = Σwᵢθ̂ᵢ / Σwᵢ
where wᵢ = 1/(σᵢ² + τ²)

Heterogeneity: I² = (Q - df) / Q × 100%
where Q = Σwᵢ(θ̂ᵢ - θ̂)²
```

### Adaptive Stopping Rule

The adaptive sampler uses a precision-based stopping criterion:

```
For each feature f:
  CI_width_f = (upper_f - lower_f) / |mean_f|
  
Stop when: max(CI_width_f) < target_ci_width
           OR total_samples >= max_samples
```

Variance-based allocation:
```
Additional samples for feature f ∝ σ_f² / Σσ_j²
```



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Shift Detection Properties

**Property 1: Time window partitioning covers all data**
*For any* dataset with timestamps and window configuration, the union of all time windows SHALL contain all data points, and windows SHALL be non-overlapping (except at boundaries).
**Validates: Requirements 1.1**

**Property 2: Drift score symmetry**
*For any* two importance distributions A and B, drift_score(A, B) SHALL equal drift_score(B, A) (symmetric test statistic).
**Validates: Requirements 1.3**

**Property 3: Same distribution yields low drift**
*For any* importance distribution split randomly into two halves, the drift score SHALL not be statistically significant at α=0.05 in at least 95% of trials.
**Validates: Requirements 1.3**

**Property 4: Drift flagging consistency**
*For any* drift score and threshold, a feature SHALL be flagged if and only if its drift score exceeds the threshold.
**Validates: Requirements 1.4**

**Property 5: Multiple testing correction increases p-values**
*For any* set of p-values, adjusted p-values SHALL be greater than or equal to original p-values.
**Validates: Requirements 1.5**

**Property 6: Group count matches unique groups**
*For any* grouping variable with k unique values, the Shift_Detector SHALL produce exactly k importance distributions.
**Validates: Requirements 2.1**

**Property 7: Pairwise comparison count**
*For any* n groups, the number of pairwise comparisons SHALL equal n*(n-1)/2.
**Validates: Requirements 2.2**

**Property 8: Effect size bounds**
*For any* pairwise comparison, effect sizes SHALL be finite real numbers and confidence intervals SHALL have lower < upper.
**Validates: Requirements 2.3**

**Property 9: Omnibus test presence**
*For any* analysis with more than 2 groups, an omnibus test result SHALL be present; for exactly 2 groups, it SHALL be absent.
**Validates: Requirements 2.4**

### Consensus Aggregation Properties

**Property 10: Model count consistency**
*For any* list of n model classes, the Consensus_Aggregator SHALL produce exactly n per-model importance distributions.
**Validates: Requirements 3.1**

**Property 11: Consensus is weighted average**
*For any* set of model importances and weights, the consensus importance SHALL equal the weighted average within numerical tolerance.
**Validates: Requirements 3.2**

**Property 12: Heterogeneity bounds**
*For any* meta-analysis, the I² statistic SHALL be in the range [0, 100] for all features.
**Validates: Requirements 3.3**

**Property 13: High heterogeneity warning**
*For any* feature with I² > 75%, the result SHALL include that feature in the high_heterogeneity_warning list.
**Validates: Requirements 3.5**

**Property 14: Ranking consistency**
*For any* consensus result, the feature ranking SHALL be consistent with sorted consensus importance values (descending).
**Validates: Requirements 3.6**

**Property 15: Correlation matrix symmetry**
*For any* set of model rankings, the pairwise correlation matrix SHALL be symmetric with diagonal values of 1.0.
**Validates: Requirements 4.1**

**Property 16: Consensus vs controversial features partition**
*For any* agreement analysis, consensus_features and controversial_features SHALL be disjoint sets.
**Validates: Requirements 4.2, 4.3**

### Adaptive Sampling Properties

**Property 17: Initial sample count**
*For any* AdaptiveBootstrapEstimator with min_samples=m, the first batch SHALL contain exactly m samples.
**Validates: Requirements 5.1**

**Property 18: CI width monotonicity**
*For any* feature, as the number of bootstrap samples increases, the confidence interval width SHALL not increase (on average, with high probability).
**Validates: Requirements 5.2**

**Property 19: Early stopping correctness**
*For any* adaptive run that stops early, all features SHALL have CI width <= target_ci_width.
**Validates: Requirements 5.3**

**Property 20: Unconverged feature identification**
*For any* adaptive run that reaches max_samples, unconverged_features SHALL contain exactly those features with CI width > target_ci_width.
**Validates: Requirements 5.4**

**Property 21: Iteration count consistency**
*For any* adaptive run, iterations * batch_size + min_samples SHALL equal total_samples (within one batch).
**Validates: Requirements 5.5**

**Property 22: Variance estimates non-negative**
*For any* set of bootstrap samples, estimated variances SHALL be non-negative for all features.
**Validates: Requirements 6.1**

**Property 23: Variance-proportional allocation**
*For any* adaptive run with variance allocation, features with higher variance SHALL receive more samples than features with lower variance.
**Validates: Requirements 6.2**

**Property 24: Coverage probability**
*For any* true importance value, the adaptive bootstrap confidence interval SHALL contain the true value with probability >= (confidence_level - 0.05) over repeated trials.
**Validates: Requirements 6.4, 9.3**

### Serialization Properties

**Property 25: ShiftDetector round-trip**
*For any* TemporalShiftResult or GroupShiftResult, saving then loading SHALL produce an equivalent result object.
**Validates: Requirements 8.1, 8.3**

**Property 26: ConsensusAggregator round-trip**
*For any* ConsensusResult, saving then loading SHALL produce an equivalent result object.
**Validates: Requirements 8.2, 8.3**

**Property 27: Reproducibility with seed**
*For any* analysis with a fixed random_state, running the same analysis twice SHALL produce identical results.
**Validates: Requirements 8.4**

## Error Handling

### Input Validation

| Error Condition | Response |
|----------------|----------|
| Timestamps not provided for temporal_shift() | Raise ValueError with clear message |
| Fewer than 2 time windows possible | Raise ValueError suggesting smaller window_size |
| Fewer than 2 groups for group_shift() | Raise ValueError requiring at least 2 groups |
| Empty group in grouping variable | Raise ValueError identifying empty group |
| Model class without fit/predict methods | Raise TypeError with required interface |
| Negative n_bootstrap | Raise ValueError |
| target_ci_width <= 0 or > 1 | Raise ValueError with valid range |
| min_samples > max_samples | Raise ValueError |

### Graceful Degradation

| Condition | Behavior |
|-----------|----------|
| Single model provided to ConsensusAggregator | Return single-model result with warning |
| All features converge before min_samples | Continue to min_samples for stability |
| High heterogeneity (I² > 90%) | Log warning, include in result, suggest model-specific analysis |
| Bootstrap sample has constant importance | Set variance to small epsilon, log warning |

## Testing Strategy

### Unit Tests

Unit tests verify specific examples and edge cases:

1. **Shift Detection**
   - Test with known identical distributions (expect no drift)
   - Test with known different distributions (expect drift)
   - Test window partitioning with edge cases (single window, many windows)
   - Test multiple testing correction against scipy reference

2. **Consensus Aggregation**
   - Test with identical models (expect low heterogeneity)
   - Test with diverse models (expect higher heterogeneity)
   - Test meta-analysis formula against manual calculation
   - Test agreement analysis with known rankings

3. **Adaptive Sampling**
   - Test early stopping with easy convergence case
   - Test max_samples limit reached
   - Test variance allocation with known high/low variance features

### Property-Based Tests

Property tests use Hypothesis to verify universal properties:

- **Test Framework**: pytest with hypothesis
- **Minimum Iterations**: 100 per property
- **Tag Format**: `Feature: advanced-feature-importance, Property N: description`

Each correctness property above will be implemented as a property-based test that generates random valid inputs and verifies the property holds.

### Integration Tests

1. End-to-end workflow: temporal shift detection on synthetic time series
2. End-to-end workflow: consensus importance with RF, XGBoost, LogisticRegression
3. End-to-end workflow: adaptive bootstrap achieving target precision
4. Serialization round-trip for all result types
5. Integration with existing StatFI visualization functions
