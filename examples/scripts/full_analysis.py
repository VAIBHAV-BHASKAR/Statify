"""
Comprehensive StatFI analysis example.

This script demonstrates all major features of StatFI:
- Bootstrap estimation
- Hypothesis testing
- ANOVA analysis
- Regression analysis
- Comprehensive visualization
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier

from statfi import StatFI
from statfi.statistical import compute_feature_characteristics

# Configuration
np.random.seed(42)
N_BOOTSTRAP = 200
N_JOBS = -1

print("="*70)
print("STATFI COMPREHENSIVE ANALYSIS")
print("="*70)

# Generate dataset
print("\n1. Generating dataset...")
X, y = make_classification(
    n_samples=2000,
    n_features=15,
    n_informative=10,
    n_redundant=3,
    n_repeated=0,
    random_state=42
)

feature_names = [
    # Demographic features
    'age', 'gender', 'education',
    # Clinical features
    'blood_pressure', 'cholesterol', 'bmi', 'heart_rate',
    # Behavioral features
    'exercise_hours', 'sleep_hours', 'stress_level',
    # Lab results
    'glucose', 'protein', 'hemoglobin',
    # Other
    'feature_14', 'feature_15'
]

print(f"   Dataset: {X.shape[0]} samples, {X.shape[1]} features")

# Initialize and fit StatFI
print(f"\n2. Fitting StatFI with {N_BOOTSTRAP} bootstrap samples...")
statfi = StatFI(
    base_method='shap',
    n_bootstrap=N_BOOTSTRAP,
    confidence_level=0.95,
    n_jobs=N_JOBS,
    random_state=42
)

statfi.fit(
    GradientBoostingClassifier,
    X, y,
    model_params={'n_estimators': 100, 'random_state': 42},
    feature_names=feature_names
)

print("   Fitting complete!")

# Summary
print("\n3. Top 10 Most Important Features:")
print("-" * 70)
summary = statfi.summary(top_k=10)

for feat in summary['top_features']:
    stars = '*' if feat['ci_lower'] > 0 else ' '
    print(f"{feat['rank']:2d}. {feat['name']:20s} "
          f"{feat['importance']:7.4f} ± {feat['std']:.4f} "
          f"[{feat['ci_lower']:.4f}, {feat['ci_upper']:.4f}] {stars}")

# Hypothesis Testing
print("\n4. Hypothesis Testing:")
print("-" * 70)

# Test top 5 features for significance
print("\n   Testing individual feature significance:")
for i in range(5):
    result = statfi.test_feature_significance(i, alpha=0.05)
    sig_marker = '✓' if result['significant'] else '✗'
    print(f"   {sig_marker} {result['feature_name']:20s} p={result['p_value']:.4f}")

# Pairwise comparisons
print("\n   Pairwise feature comparisons (top 5):")
for i in range(4):
    result = statfi.compare_features(i, i+1, alpha=0.05)
    diff_marker = '≠' if result['significant'] else '='
    print(f"   {feature_names[i]:15s} {diff_marker} {feature_names[i+1]:15s} "
          f"(p={result['p_value']:.4f})")

# ANOVA Analysis
print("\n5. ANOVA Analysis:")
print("-" * 70)

# Define feature groups
groups = {
    'Demographic': [0, 1, 2],
    'Clinical': [3, 4, 5, 6],
    'Behavioral': [7, 8, 9],
    'Lab': [10, 11, 12]
}

print(f"\n   Feature groups:")
for group_name, indices in groups.items():
    features = [feature_names[i] for i in indices]
    print(f"   - {group_name}: {', '.join(features)}")

print("\n   Running ANOVA...")
anova_result = statfi.anova(groups, alpha=0.05, post_hoc='tukey')

print(f"\n   F-statistic: {anova_result.anova_table.loc['Between Groups', 'F']:.4f}")
print(f"   p-value: {anova_result.anova_table.loc['Between Groups', 'p-value']:.4f}")
print(f"   η² (eta-squared): {anova_result.effect_sizes['eta_squared']:.4f}")

if anova_result.post_hoc is not None:
    print(f"\n   Post-hoc comparisons (significant only):")
    sig_comparisons = anova_result.post_hoc[anova_result.post_hoc['Significant']]
    for _, row in sig_comparisons.iterrows():
        print(f"   {row['Group 1']:12s} ≠ {row['Group 2']:12s} (p={row['p-value']:.4f})")

# Regression Analysis
print("\n6. Regression Analysis:")
print("-" * 70)

print("\n   Computing feature characteristics...")
characteristics = compute_feature_characteristics(X, y)

print("\n   Fitting regression model...")
regression = statfi.regression_analysis(X_train=X, y_train=y)

summary_reg = regression.summary()
print(f"\n   R²: {summary_reg.r_squared:.4f}")
print(f"   Adjusted R²: {summary_reg.adj_r_squared:.4f}")
print(f"   F-statistic: {summary_reg.f_statistic:.4f} (p={summary_reg.f_pvalue:.4f})")

# Check assumptions
print("\n   Checking regression assumptions...")
assumptions = regression.check_assumptions()

print(f"   - Normality (Shapiro-Wilk): p={assumptions['normality']['shapiro_wilk']['p_value']:.4f}")
print(f"   - Homoscedasticity (Breusch-Pagan): p={assumptions['homoscedasticity']['p_value']:.4f}")

if assumptions['multicollinearity']['high_vif_features']:
    print(f"   ⚠ High multicollinearity detected in: {', '.join(assumptions['multicollinearity']['high_vif_features'])}")
else:
    print(f"   ✓ No high multicollinearity detected")

# Visualizations
print("\n7. Generating Visualizations:")
print("-" * 70)

print("\n   Creating plots...")

# 1. Main importance plot
fig1, ax1 = statfi.plot_importance(top_k=15)
fig1.savefig('full_importance.png', dpi=300, bbox_inches='tight')
print("   ✓ full_importance.png")

# 2. Bootstrap distributions
fig2, axes2 = statfi.plot_distributions(feature_indices=[0, 1, 2, 3, 4, 5], n_cols=3)
fig2.savefig('bootstrap_distributions_full.png', dpi=300, bbox_inches='tight')
print("   ✓ bootstrap_distributions_full.png")

# 3. ANOVA visualization
from statfi.visualization import plot_anova_groups
fig3, ax3 = plot_anova_groups(
    anova_result,
    statfi.bootstrap_estimator_.bootstrap_samples_,
    groups,
    kind='box'
)
fig3.savefig('anova_groups.png', dpi=300, bbox_inches='tight')
print("   ✓ anova_groups.png")

# 4. Regression diagnostics
from statfi.visualization import plot_regression_diagnostics
fig4, axes4 = plot_regression_diagnostics(regression)
fig4.savefig('regression_diagnostics.png', dpi=300, bbox_inches='tight')
print("   ✓ regression_diagnostics.png")

# Generate comprehensive report
print("\n8. Generating Comprehensive Report:")
print("-" * 70)
statfi.generate_report('comprehensive_report.html')
print("   ✓ comprehensive_report.html")

# Save results
print("\n9. Saving Results:")
print("-" * 70)
statfi.save('statfi_results.pkl')
print("   ✓ statfi_results.pkl")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)

print("\nGenerated files:")
print("  - full_importance.png")
print("  - bootstrap_distributions_full.png")
print("  - anova_groups.png")
print("  - regression_diagnostics.png")
print("  - comprehensive_report.html")
print("  - statfi_results.pkl")

print("\nKey findings:")
print(f"  - Most important feature: {summary['top_features'][0]['name']}")
print(f"  - ANOVA shows group differences (p={anova_result.anova_table.loc['Between Groups', 'p-value']:.4f})")
print(f"  - Regression model R² = {summary_reg.r_squared:.4f}")
