"""
Demo: ConsensusAggregator - Multi-Model Feature Importance

This script demonstrates how to aggregate feature importance across
multiple ML models to find features that are robustly important
regardless of model architecture.

What it does:
1. Creates synthetic data where features 0 and 2 are truly important
2. Fits 3 different model types (Random Forest, Logistic Regression, Decision Tree)
3. Computes bootstrap importance for each model
4. Combines them using meta-analysis to get consensus importance
5. Reports which features all models agree are important
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from statfi.consensus import ConsensusAggregator

def main():
    print("=" * 60)
    print("ConsensusAggregator Demo - Multi-Model Feature Importance")
    print("=" * 60)
    
    # Generate synthetic data with known important features
    print("\n1. Generating synthetic data...")
    np.random.seed(42)
    n_samples = 200
    n_features = 5
    
    X = np.random.randn(n_samples, n_features)
    # Target depends on features 0 and 2 (these are the "true" important features)
    y = (X[:, 0] + 0.5 * X[:, 2] + 0.1 * np.random.randn(n_samples) > 0).astype(int)
    
    feature_names = ['feature_0', 'feature_1', 'feature_2', 'feature_3', 'feature_4']
    print(f"   - {n_samples} samples, {n_features} features")
    print(f"   - True important features: feature_0, feature_2")
    
    # Define models to compare
    print("\n2. Setting up models...")
    model_classes = [
        RandomForestClassifier,
        LogisticRegression,
        DecisionTreeClassifier
    ]
    model_params = [
        {'n_estimators': 20, 'random_state': 42, 'max_depth': 5},
        {'random_state': 42, 'max_iter': 500},
        {'random_state': 42, 'max_depth': 5}
    ]
    print(f"   - RandomForestClassifier")
    print(f"   - LogisticRegression")
    print(f"   - DecisionTreeClassifier")
    
    # Run consensus aggregation
    print("\n3. Running consensus aggregation (this may take a moment)...")
    aggregator = ConsensusAggregator(
        meta_method='dl',      # DerSimonian-Laird meta-analysis
        n_bootstrap=100,       # Bootstrap samples per model
        random_state=42
    )
    
    aggregator.fit(
        model_classes=model_classes,
        X=X,
        y=y,
        model_params=model_params,
        importance_method='permutation',
        feature_names=feature_names
    )
    
    # Get consensus results
    print("\n4. Results:")
    print("-" * 60)
    result = aggregator.consensus_importance()
    print(result.summary())
    
    # Show ranking
    print("\n5. Feature Ranking (by consensus importance):")
    print("-" * 60)
    ranking_df = result.ranking()
    print(ranking_df.to_string(index=False))
    
    # Show per-model importance
    print("\n6. Per-Model Importance:")
    print("-" * 60)
    for model_name in result.model_names:
        imp = result.per_model_importance[model_name]
        print(f"\n   {model_name}:")
        for i, fname in enumerate(feature_names):
            print(f"      {fname}: {imp[i]:.4f}")
    
    # Interpretation
    print("\n7. Interpretation:")
    print("-" * 60)
    print("   The consensus importance combines all models using meta-analysis.")
    print("   Features with high I² (>75%) have high disagreement between models.")
    print("   Features ranked highest are robustly important across all models.")
    
    if result.high_heterogeneity_warning:
        print(f"\n   ⚠️  High heterogeneity warning for: {result.high_heterogeneity_warning}")
        print("      These features have inconsistent importance across models.")
    else:
        print("\n   ✓ No high heterogeneity warnings - models generally agree.")

if __name__ == "__main__":
    main()
