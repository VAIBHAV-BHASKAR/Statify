# StatFI Quick Start Guide

This notebook provides a quick introduction to StatFI (Statistical Feature Importance).

## Installation

```bash
pip install statfi
# or with optional dependencies
pip install statfi[all]
```

## 1. Import Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from statfi import StatFI

# Set random seed
np.random.seed(42)
```

## 2. Generate Sample Data

```python
# Create a synthetic classification dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

# Create feature names
feature_names = [f'Feature_{i}' for i in range(X.shape[1])]

print(f"Dataset shape: {X.shape}")
print(f"Class distribution: {np.bincount(y)}")
```

## 3. Initialize StatFI

```python
# Initialize StatFI with desired parameters
statfi = StatFI(
    base_method='shap',          # Importance method
    n_bootstrap=100,              # Number of bootstrap samples
    confidence_level=0.95,        # Confidence level
    n_jobs=-1,                    # Use all CPUs
    random_state=42,              # For reproducibility
    verbose=True                  # Show progress
)
```

## 4. Fit StatFI

```python
# Fit StatFI on your model and data
statfi.fit(
    model_class=RandomForestClassifier,
    X=X,
    y=y,
    model_params={'n_estimators': 100, 'random_state': 42},
    feature_names=feature_names
)
```

## 5. View Results

```python
# Get summary of top features
summary = statfi.summary(top_k=10)

print("\\nTop 10 Features:")
print("-" * 80)
for feat in summary['top_features']:
    print(f"{feat['rank']:2d}. {feat['name']:15s} "
          f"Importance: {feat['importance']:.4f} ± {feat['std']:.4f} "
          f"95% CI: [{feat['ci_lower']:.4f}, {feat['ci_upper']:.4f}]")
```

## 6. Statistical Testing

```python
# Test if top feature is significantly important
test_result = statfi.test_feature_significance(feature_idx=0, alpha=0.05)

print(f"\\nFeature: {test_result['feature_name']}")
print(f"Mean importance: {test_result['mean']:.4f}")
print(f"p-value: {test_result['p_value']:.4f}")
print(f"Significant: {test_result['significant']}")
print(f"\\nInterpretation: {test_result['interpretation']}")
```

```python
# Compare two features
comparison = statfi.compare_features(feature_i=0, feature_j=1)

print(f"\\nComparing {comparison['feature_i_name']} vs {comparison['feature_j_name']}")
print(f"Mean difference: {comparison['mean_difference']:.4f}")
print(f"p-value: {comparison['p_value']:.4f}")
print(f"Significantly different: {comparison['significant']}")
```

## 7. Visualizations

```python
# Plot feature importance with confidence intervals
fig, ax = statfi.plot_importance(top_k=10, figsize=(10, 6))
plt.show()
```

```python
# Plot bootstrap distributions for top 3 features
fig, axes = statfi.plot_distributions(
    feature_indices=[0, 1, 2],
    n_cols=3,
    figsize=(15, 4)
)
plt.tight_layout()
plt.show()
```

## 8. ANOVA Analysis (Optional)

```python
# Define feature groups
groups = {
    'Group A': [0, 1, 2, 3],
    'Group B': [4, 5, 6],
    'Group C': [7, 8, 9]
}

# Perform ANOVA
anova_result = statfi.anova(groups, alpha=0.05, post_hoc='tukey')

# View results
print(anova_result.summary())
```

```python
# Visualize ANOVA results
from statfi.visualization import plot_anova_groups

fig, ax = plot_anova_groups(
    anova_result,
    statfi.bootstrap_estimator_.bootstrap_samples_,
    groups,
    kind='box'
)
plt.show()
```

## 9. Save Results

```python
# Save StatFI results for later use
statfi.save('my_analysis.pkl')

# Generate HTML report
statfi.generate_report('analysis_report.html')

print("Results saved!")
```

## 10. Load Results

```python
# Load previously saved results
from statfi import StatFI

loaded_statfi = StatFI.load('my_analysis.pkl')

# Access results
print(f"Number of features: {loaded_statfi.n_features_}")
print(f"Bootstrap samples: {loaded_statfi.n_bootstrap}")
```

## Next Steps

- Explore advanced features like regression analysis
- Try different importance methods (LIME, Permutation)
- Experiment with different models
- Analyze your own datasets

For more information, visit the [StatFI documentation](https://statfi.readthedocs.io).
