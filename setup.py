"""Setup script for StatFI."""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

# Read version
version_dict = {}
with open(this_directory / "statfi" / "__version__.py") as f:
    exec(f.read(), version_dict)

setup(
    name="statfi",
    version=version_dict['__version__'],
    author="StatFI Contributors",
    author_email="statfi@example.com",
    description="Statistical Feature Importance with Uncertainty Quantification",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/statfi",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "docs", "benchmarks"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.3.0",
        "seaborn>=0.11.0",
        "joblib>=1.0.0",
        "tqdm>=4.60.0",
        "statsmodels>=0.13.0",
    ],
    extras_require={
        "shap": ["shap>=0.40.0"],
        "lime": ["lime>=0.2.0"],
        "all": ["shap>=0.40.0", "lime>=0.2.0"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
            "sphinx>=4.5.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
    keywords=[
        "feature-importance",
        "machine-learning",
        "interpretability",
        "explainable-ai",
        "bootstrap",
        "uncertainty-quantification",
        "statistical-analysis",
        "shap",
        "lime",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/statfi/issues",
        "Source": "https://github.com/yourusername/statfi",
        "Documentation": "https://statfi.readthedocs.io",
    },
)
