"""Statistical analysis modules for StatFI."""

from .hypothesis_tests import (
    HypothesisTest,
    OneSampleTTest,
    PairedTTest,
    FTest,
    test_feature_significance,
    compare_features,
    compute_effect_size,
    multiple_testing_correction
)
from .anova import ANOVAAnalysis, ANOVAResult
from .regression import (
    FeatureImportanceRegression,
    RegressionSummary,
    compute_feature_characteristics
)

__all__ = [
    'HypothesisTest',
    'OneSampleTTest',
    'PairedTTest',
    'FTest',
    'test_feature_significance',
    'compare_features',
    'compute_effect_size',
    'multiple_testing_correction',
    'ANOVAAnalysis',
    'ANOVAResult',
    'FeatureImportanceRegression',
    'RegressionSummary',
    'compute_feature_characteristics',
]
