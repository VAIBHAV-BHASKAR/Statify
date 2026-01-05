"""
Basic example of using StatFI.

This script demonstrates the core functionality of StatFI including:
- Fitting a model with bootstrap
- Computing confidence intervals
- Statistical testing
- Visualization
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from statfi import StatFI

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic dataset
print("Generating synthetic dataset...")
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_repeated=0,
    random_state=42
)

# Feature names
feature_names = [f'Feature_{i}' for i in range(X.shape[1])]

# Initialize StatFI
print("\nInitializing StatFI...")
statfi = StatFI(
    base_method='shap',
    n_bootstrap=100,  # Use more for production
    confidence_level=0.95,
    n_jobs=-1,
    random_state=42,
    verbose=True
)

# Fit StatFI
print("\nFitting StatFI (this may take a while)...")
statfi.fit(
    model_class=RandomForestClassifier,
    X=X,
    y=y,
    model_params={'n_estimators': 100, 'random_state': 42},
    feature_names=feature_names
)

# Get summary
print("\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)
summary = statfi.summary(top_k=10)

for feat in summary['top_features']:
    print(f"\n{feat['rank']}. {feat['name']}")
    print(f"   Importance: {feat['importance']:.4f}")
    print(f"   Std: {feat['std']:.4f}")
    print(f"   95% CI: [{feat['ci_lower']:.4f}, {feat['ci_upper']:.4f}]")

# Test feature significance
print("\n" + "="*70)
print("STATISTICAL TESTING")
print("="*70)

print("\n1. Testing significance of top feature...")
sig_test = statfi.test_feature_significance(feature_idx=0, alpha=0.05)
print(f"   Feature: {sig_test['feature_name']}")
print(f"   p-value: {sig_test['p_value']:.4f}")
print(f"   Significant: {sig_test['significant']}")
print(f"   Interpretation: {sig_test['interpretation']}")

# Compare two features
print("\n2. Comparing top two features...")
comparison = statfi.compare_features(feature_i=0, feature_j=1, alpha=0.05)
print(f"   Feature 1: {comparison['feature_i_name']}")
print(f"   Feature 2: {comparison['feature_j_name']}")
print(f"   Mean difference: {comparison['mean_difference']:.4f}")
print(f"   p-value: {comparison['p_value']:.4f}")
print(f"   Significantly different: {comparison['significant']}")

# Visualization
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

print("\n1. Plotting feature importance with confidence intervals...")
fig, ax = statfi.plot_importance(top_k=10)
fig.savefig('importance_with_ci.png', dpi=300, bbox_inches='tight')
print("   Saved: importance_with_ci.png")

print("\n2. Plotting bootstrap distributions for top 3 features...")
fig, axes = statfi.plot_distributions(feature_indices=[0, 1, 2])
fig.savefig('bootstrap_distributions.png', dpi=300, bbox_inches='tight')
print("   Saved: bootstrap_distributions.png")

# Generate report
print("\n3. Generating comprehensive report...")
statfi.generate_report('statfi_report.html')
print("   Saved: statfi_report.html")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print("\nNext steps:")
print("- Review the visualizations")
print("- Read the HTML report")
print("- Try ANOVA analysis for grouped features")
print("- Perform regression analysis")
