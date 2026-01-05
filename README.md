# StatFI: Statistical Feature Importance

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**StatFI** is a comprehensive Python package for computing and analyzing feature importance with statistical uncertainty quantification using bootstrap resampling. It provides a unified interface for multiple importance methods (SHAP, LIME, Permutation) and includes extensive statistical testing capabilities.

## ✨ Key Features

- **Bootstrap-based Uncertainty Quantification**: Compute confidence intervals for feature importance
- **Multiple Importance Methods**: Support for SHAP, LIME, Permutation Importance, and Integrated Gradients
- **Statistical Testing**: Hypothesis tests, ANOVA, and regression analysis
- **Publication-Quality Visualizations**: Beautiful plots ready for papers
- **Easy-to-Use API**: Simple interface for complex analyses
- **Parallel Processing**: Efficient computation using joblib
- **Caching**: Smart caching for faster repeated analyses

## 📦 Installation

### Basic Installation

```bash
pip install statfi
```

### With Optional Dependencies

```bash
# With SHAP support
pip install statfi[shap]

# With LIME support
pip install statfi[lime]

# With all optional features
pip install statfi[all]

# For development
pip install statfi[dev]
```

### From Source

```bash
git clone https://github.com/yourusername/statfi.git
cd statfi
pip install -e .
```

## 🚀 Quick Start

```python
from statfi import StatFI
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

# Generate sample data
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

# Initialize StatFI
statfi = StatFI(base_method='shap', n_bootstrap=500, random_state=42)

# Fit
statfi.fit(
    RandomForestClassifier,
    X, y,
    model_params={'n_estimators': 100, 'random_state': 42}
)

# Get summary
summary = statfi.summary()
print(summary)

# Test feature significance
result = statfi.test_feature_significance(feature_idx=0)
print(f"p-value: {result['p_value']:.4f}")

# Visualize
fig, ax = statfi.plot_importance(top_k=10)
```

## 📊 Usage Examples

### 1. Basic Feature Importance with Confidence Intervals

```python
from statfi import StatFI
from sklearn.ensemble import GradientBoostingClassifier

# Initialize and fit
statfi = StatFI(n_bootstrap=1000, confidence_level=0.95)
statfi.fit(GradientBoostingClassifier, X_train, y_train)

# Plot results
statfi.plot_importance(top_k=15)
```

### 2. Statistical Hypothesis Testing

```python
# Test if a feature is significantly important
test_result = statfi.test_feature_significance(
    feature_idx=0,
    alpha=0.05,
    null_value=0.0
)

print(test_result['interpretation'])

# Compare two features
comparison = statfi.compare_features(feature_i=0, feature_j=1)
print(f"Features differ: {comparison['significant']}")
```

### 3. ANOVA Analysis

```python
# Define feature groups
groups = {
    'demographic': [0, 1, 2],
    'clinical': [3, 4, 5, 6],
    'behavioral': [7, 8, 9]
}

# Perform ANOVA
anova_result = statfi.anova(groups, post_hoc='tukey')
print(anova_result.summary())

# Visualize
from statfi.visualization import plot_anova_groups
fig, ax = plot_anova_groups(anova_result, statfi.bootstrap_estimator_.bootstrap_samples_, groups)
```

### 4. Regression Analysis

```python
from statfi.statistical import compute_feature_characteristics

# Compute feature characteristics
characteristics = compute_feature_characteristics(X_train, y_train)

# Fit regression model
regression = statfi.regression_analysis(X_train=X_train, y_train=y_train)

# View summary
summary = regression.summary()
print(summary)

# Check diagnostics
diagnostics = regression.diagnostics()
from statfi.visualization import plot_regression_diagnostics
fig, axes = plot_regression_diagnostics(regression)
```

### 5. Generate Comprehensive Report

```python
# Generate HTML report with all analyses
statfi.generate_report('analysis_report.html', include_plots=True)
```

## 🏗️ Architecture

StatFI is organized into several modules:

- **`statfi.core`**: Core bootstrap and importance computation
- **`statfi.statistical`**: Hypothesis tests, ANOVA, and regression
- **`statfi.visualization`**: Plotting functions
- **`statfi.utils`**: Utilities for validation, parallelization, caching

## 📖 Documentation

Full documentation is available at [statfi.readthedocs.io](https://statfi.readthedocs.io)

### Main Components

#### BootstrapEstimator
Performs bootstrap resampling to estimate feature importance distributions:
```python
from statfi.core import BootstrapEstimator

boot = BootstrapEstimator(n_bootstrap=1000, method='nonparametric')
boot.fit(model_class, X, y, importance_method='shap')
```

#### Statistical Tests
```python
from statfi.statistical import test_feature_significance, compare_features

# Test significance
result = test_feature_significance(bootstrap_estimator, feature_idx=0)

# Compare features
comparison = compare_features(bootstrap_estimator, feature_i=0, feature_j=1)
```

#### Visualization
```python
from statfi.visualization import plot_importance_with_ci

fig, ax = plot_importance_with_ci(bootstrap_estimator, top_k=15)
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=statfi --cov-report=html

# Run specific test file
pytest tests/test_bootstrap.py
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use StatFI in your research, please cite:

```bibtex
@software{statfi2024,
  author = {StatFI Contributors},
  title = {StatFI: Statistical Feature Importance with Uncertainty Quantification},
  year = {2024},
  url = {https://github.com/yourusername/statfi}
}
```

## 🙏 Acknowledgments

- Built on top of excellent packages: scikit-learn, SHAP, LIME, scipy, statsmodels
- Inspired by the need for rigorous statistical analysis in ML interpretability

## 📞 Contact

For questions and support, please open an issue on GitHub or contact statfi@example.com

---

**Made with ❤️ by the StatFI team**
