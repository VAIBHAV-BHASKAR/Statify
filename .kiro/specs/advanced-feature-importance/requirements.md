# Requirements Document

## Introduction

This document specifies requirements for extending StatFI with three novel research capabilities: (1) Temporal/Distribution Shift Detection for feature importance, (2) Multi-Model Consensus Importance aggregation, and (3) Sample-Efficient Importance Estimation. Together, these form a unified framework called "Robust Feature Importance" (RFI) that addresses critical gaps in current ML interpretability research.

## Glossary

- **StatFI**: The existing Statistical Feature Importance package providing bootstrap-based uncertainty quantification
- **Shift_Detector**: Component that detects changes in feature importance distributions across time windows or data subsets
- **Consensus_Aggregator**: Component that combines importance estimates from multiple model architectures into a unified ranking with uncertainty
- **Adaptive_Sampler**: Component that uses sequential estimation to achieve target precision with minimal bootstrap iterations
- **Importance_Distribution**: The bootstrap distribution of feature importance values for a single feature
- **Drift_Score**: A statistical measure quantifying the magnitude of importance shift between two time periods or distributions
- **Consensus_Importance**: The aggregated importance score across multiple models with associated uncertainty bounds
- **Convergence_Criterion**: The stopping condition for adaptive sampling based on confidence interval width or stability

## Requirements

### Requirement 1: Temporal Importance Shift Detection

**User Story:** As a ML practitioner, I want to detect when feature importance changes significantly over time, so that I can identify concept drift and maintain model reliability.

#### Acceptance Criteria

1. WHEN a user provides time-indexed data with timestamps, THE Shift_Detector SHALL partition data into configurable time windows
2. WHEN computing importance for each time window, THE Shift_Detector SHALL use the existing BootstrapEstimator to obtain distributions
3. WHEN comparing two time windows, THE Shift_Detector SHALL compute a Drift_Score using a two-sample statistical test (Kolmogorov-Smirnov or permutation test)
4. WHEN the Drift_Score exceeds a user-specified threshold, THE Shift_Detector SHALL flag the feature as having significant drift
5. WHEN multiple features are analyzed, THE Shift_Detector SHALL apply multiple testing correction to control false discovery rate
6. THE Shift_Detector SHALL provide visualization of importance trajectories over time with confidence bands

### Requirement 2: Distribution Shift Detection Across Subpopulations

**User Story:** As a researcher, I want to detect when feature importance differs across data subpopulations, so that I can identify fairness issues or heterogeneous effects.

#### Acceptance Criteria

1. WHEN a user provides a grouping variable (e.g., demographic attribute), THE Shift_Detector SHALL compute separate importance distributions per group
2. WHEN comparing groups, THE Shift_Detector SHALL perform pairwise statistical tests for importance differences
3. WHEN significant differences exist, THE Shift_Detector SHALL report effect sizes and confidence intervals for the differences
4. IF more than two groups are provided, THEN THE Shift_Detector SHALL perform an omnibus test (ANOVA-like) before pairwise comparisons
5. THE Shift_Detector SHALL generate comparison visualizations showing group-wise importance with uncertainty

### Requirement 3: Multi-Model Consensus Importance

**User Story:** As a researcher, I want to aggregate feature importance across multiple model types, so that I can identify features that are robustly important regardless of model architecture.

#### Acceptance Criteria

1. WHEN a user provides multiple model classes, THE Consensus_Aggregator SHALL fit each model and compute bootstrap importance distributions
2. THE Consensus_Aggregator SHALL combine importance distributions using a meta-analytic approach (random effects model)
3. WHEN aggregating, THE Consensus_Aggregator SHALL account for heterogeneity across models using I² statistic
4. THE Consensus_Aggregator SHALL produce Consensus_Importance scores with confidence intervals that reflect both within-model and between-model uncertainty
5. WHEN heterogeneity is high (I² > 75%), THE Consensus_Aggregator SHALL warn the user and report model-specific results
6. THE Consensus_Aggregator SHALL rank features by consensus importance and provide a stability score indicating cross-model agreement

### Requirement 4: Model Agreement Analysis

**User Story:** As a practitioner, I want to understand which features have consistent importance across models versus which are model-dependent, so that I can make robust feature selection decisions.

#### Acceptance Criteria

1. THE Consensus_Aggregator SHALL compute pairwise correlation of feature rankings across models
2. THE Consensus_Aggregator SHALL identify "consensus features" where all models agree on high/low importance
3. THE Consensus_Aggregator SHALL identify "controversial features" where models disagree significantly
4. THE Consensus_Aggregator SHALL provide a model agreement matrix visualization

### Requirement 5: Adaptive Bootstrap Sampling

**User Story:** As a user with computational constraints, I want to achieve reliable importance estimates with fewer bootstrap iterations, so that I can analyze larger datasets efficiently.

#### Acceptance Criteria

1. WHEN initialized with adaptive mode, THE Adaptive_Sampler SHALL start with a small number of bootstrap samples (e.g., 50)
2. AFTER each batch of samples, THE Adaptive_Sampler SHALL compute current confidence interval widths for all features
3. WHEN all features meet the target precision (CI width < threshold), THE Adaptive_Sampler SHALL stop early
4. WHEN a maximum iteration limit is reached, THE Adaptive_Sampler SHALL stop and report which features did not converge
5. THE Adaptive_Sampler SHALL track and report the number of iterations required for convergence
6. THE Adaptive_Sampler SHALL provide at least 30% reduction in average iterations compared to fixed-sample bootstrap for typical datasets

### Requirement 6: Feature-Specific Adaptive Allocation

**User Story:** As a researcher, I want the system to allocate more bootstrap samples to high-variance features, so that computational resources are used efficiently.

#### Acceptance Criteria

1. THE Adaptive_Sampler SHALL estimate variance of importance for each feature after initial samples
2. THE Adaptive_Sampler SHALL allocate additional samples proportionally to features with higher variance
3. WHEN a feature's confidence interval meets the target precision, THE Adaptive_Sampler SHALL reduce sampling for that feature
4. THE Adaptive_Sampler SHALL maintain valid statistical inference despite adaptive allocation

### Requirement 7: Unified API Integration

**User Story:** As a StatFI user, I want the new capabilities to integrate seamlessly with the existing API, so that I can adopt them without relearning the framework.

#### Acceptance Criteria

1. THE StatFI class SHALL expose new methods: `detect_shift()`, `consensus_importance()`, and `fit_adaptive()`
2. WHEN using new methods, THE system SHALL reuse existing BootstrapEstimator infrastructure
3. THE new components SHALL follow the same patterns for configuration, logging, and caching as existing components
4. THE new components SHALL produce results compatible with existing visualization functions

### Requirement 8: Serialization and Reproducibility

**User Story:** As a researcher, I want to save and load analysis results including shift detection and consensus results, so that I can reproduce and share my findings.

#### Acceptance Criteria

1. THE Shift_Detector SHALL support save/load operations for detected shifts and temporal importance data
2. THE Consensus_Aggregator SHALL support save/load operations including per-model results
3. WHEN loading saved results, THE system SHALL restore all computed statistics without recomputation
4. THE system SHALL store random seeds and configuration to enable exact reproducibility

### Requirement 9: Statistical Validity

**User Story:** As a statistician, I want the methods to have sound statistical foundations, so that I can trust the results for publication.

#### Acceptance Criteria

1. THE Shift_Detector SHALL use non-parametric tests that do not assume normality of importance distributions
2. THE Consensus_Aggregator SHALL use established meta-analysis methodology (DerSimonian-Laird or REML)
3. THE Adaptive_Sampler SHALL maintain nominal coverage of confidence intervals despite adaptive stopping
4. THE system SHALL document all statistical assumptions and provide diagnostics for assumption violations
