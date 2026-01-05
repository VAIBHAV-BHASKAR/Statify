"""
Property-based tests for Consensus Aggregation module.

Uses Hypothesis to verify universal correctness properties.
Feature: advanced-feature-importance
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, settings, assume

from statfi.consensus import ConsensusAggregator


class TestModelCountProperties:
    """Property tests for model count consistency."""
    
    @given(
        n_models=st.integers(min_value=1, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=100, deadline=None)
    def test_model_count_consistency(self, n_models, n_samples, n_features):
        """
        Property 10: Model count consistency
        
        For any list of n model classes, the Consensus_Aggregator SHALL 
        produce exactly n per-model importance distributions.
        
        **Validates: Requirements 3.1**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes based on n_models
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        # Model params for each
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        # Verify model count matches
        assert len(aggregator.model_names_) == n_models, \
            f"Expected {n_models} model names, got {len(aggregator.model_names_)}"
        
        assert len(aggregator.per_model_importance_) == n_models, \
            f"Expected {n_models} importance distributions, got {len(aggregator.per_model_importance_)}"
        
        assert len(aggregator.per_model_ci_) == n_models, \
            f"Expected {n_models} CI distributions, got {len(aggregator.per_model_ci_)}"
        
        assert len(aggregator.per_model_variance_) == n_models, \
            f"Expected {n_models} variance distributions, got {len(aggregator.per_model_variance_)}"
        
        # Verify consensus result also has correct model count
        result = aggregator.consensus_importance()
        
        assert len(result.model_names) == n_models, \
            f"Expected {n_models} model names in result, got {len(result.model_names)}"
        
        assert result.model_weights.shape[0] == n_models, \
            f"Expected {n_models} rows in model_weights, got {result.model_weights.shape[0]}"


class TestConsensusWeightedAverageProperties:
    """Property tests for consensus weighted average."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=100, deadline=None)
    def test_consensus_is_weighted_average(self, n_models, n_samples, n_features):
        """
        Property 11: Consensus is weighted average
        
        For any set of model importances and weights, the consensus importance 
        SHALL equal the weighted average within numerical tolerance.
        
        **Validates: Requirements 3.2**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.consensus_importance()
        
        # Verify consensus is weighted average
        for f_idx in range(n_features):
            # Get per-model importance for this feature
            importances = np.array([
                aggregator.per_model_importance_[name][f_idx]
                for name in aggregator.model_names_
            ])
            
            # Get weights for this feature
            weights = result.model_weights[:, f_idx]
            
            # Compute expected weighted average
            expected = np.sum(weights * importances)
            actual = result.consensus_importance[f_idx]
            
            # Verify within tolerance
            assert np.isclose(actual, expected, rtol=1e-5), \
                f"Consensus for feature {f_idx} is not weighted average: " \
                f"expected {expected}, got {actual}"


class TestHeterogeneityBoundsProperties:
    """Property tests for heterogeneity bounds."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=100, deadline=None)
    def test_heterogeneity_bounds(self, n_models, n_samples, n_features):
        """
        Property 12: Heterogeneity bounds
        
        For any meta-analysis, the I² statistic SHALL be in the range [0, 100] 
        for all features.
        
        **Validates: Requirements 3.3**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.consensus_importance()
        
        # Verify I² is in [0, 100] for all features
        for f_idx in range(n_features):
            i2 = result.heterogeneity_i2[f_idx]
            
            assert 0 <= i2 <= 100, \
                f"I² for feature {f_idx} out of bounds: {i2}"
            
            # Also verify Q is non-negative
            q = result.heterogeneity_q[f_idx]
            assert q >= 0, \
                f"Q statistic for feature {f_idx} is negative: {q}"
            
            # Verify p-value is in [0, 1]
            p = result.heterogeneity_p[f_idx]
            assert 0 <= p <= 1, \
                f"P-value for feature {f_idx} out of bounds: {p}"


class TestHighHeterogeneityWarningProperties:
    """Property tests for high heterogeneity warning."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=100, deadline=None)
    def test_high_heterogeneity_warning(self, n_models, n_samples, n_features):
        """
        Property 13: High heterogeneity warning
        
        For any feature with I² > 75%, the result SHALL include that feature 
        in the high_heterogeneity_warning list.
        
        **Validates: Requirements 3.5**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.consensus_importance()
        feature_names = result.feature_names or [f"feature_{i}" for i in range(n_features)]
        
        # Verify all features with I² > 75% are in warning list
        for f_idx in range(n_features):
            i2 = result.heterogeneity_i2[f_idx]
            feat_name = feature_names[f_idx]
            
            if i2 > 75:
                assert feat_name in result.high_heterogeneity_warning, \
                    f"Feature {feat_name} has I²={i2} > 75% but not in warning list"
            else:
                assert feat_name not in result.high_heterogeneity_warning, \
                    f"Feature {feat_name} has I²={i2} <= 75% but is in warning list"


class TestRankingConsistencyProperties:
    """Property tests for ranking consistency."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=3, max_value=5)
    )
    @settings(max_examples=100, deadline=None)
    def test_ranking_consistency(self, n_models, n_samples, n_features):
        """
        Property 14: Ranking consistency
        
        For any consensus result, the feature ranking SHALL be consistent 
        with sorted consensus importance values (descending by absolute value).
        
        **Validates: Requirements 3.6**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.consensus_importance()
        ranking_df = result.ranking()
        
        # Verify ranking is consistent with sorted importance
        # Get importance values in ranking order
        ranked_importances = ranking_df['importance'].values
        
        # Compute expected order (descending by absolute value)
        expected_order = np.argsort(-np.abs(result.consensus_importance))
        expected_importances = result.consensus_importance[expected_order]
        
        # Verify order matches
        assert np.allclose(ranked_importances, expected_importances), \
            f"Ranking not consistent with sorted importance. " \
            f"Ranked: {ranked_importances}, Expected: {expected_importances}"
        
        # Verify ranks are sequential starting from 1
        ranks = ranking_df['rank'].values
        expected_ranks = np.arange(1, n_features + 1)
        
        assert np.array_equal(ranks, expected_ranks), \
            f"Ranks not sequential: {ranks}"


class TestCorrelationMatrixSymmetryProperties:
    """Property tests for correlation matrix symmetry."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=3, max_value=5)
    )
    @settings(max_examples=100, deadline=None)
    def test_correlation_matrix_symmetry(self, n_models, n_samples, n_features):
        """
        Property 15: Correlation matrix symmetry
        
        For any set of model rankings, the pairwise correlation matrix SHALL 
        be symmetric with diagonal values of 1.0.
        
        **Validates: Requirements 4.1**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.agreement_analysis()
        agreement_matrix = result.agreement_matrix
        
        # Verify matrix is square with correct dimensions
        assert agreement_matrix.shape == (n_models, n_models), \
            f"Expected shape ({n_models}, {n_models}), got {agreement_matrix.shape}"
        
        # Verify diagonal values are 1.0
        for i in range(n_models):
            assert np.isclose(agreement_matrix[i, i], 1.0), \
                f"Diagonal element [{i},{i}] is {agreement_matrix[i, i]}, expected 1.0"
        
        # Verify symmetry: matrix[i,j] == matrix[j,i]
        for i in range(n_models):
            for j in range(i + 1, n_models):
                assert np.isclose(agreement_matrix[i, j], agreement_matrix[j, i]), \
                    f"Matrix not symmetric at [{i},{j}]: " \
                    f"{agreement_matrix[i, j]} != {agreement_matrix[j, i]}"



class TestConsensusControversialPartitionProperties:
    """Property tests for consensus vs controversial features partition."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=3, max_value=5),
        consensus_threshold=st.floats(min_value=0.6, max_value=0.95),
        controversy_threshold=st.floats(min_value=0.1, max_value=0.5)
    )
    @settings(max_examples=100, deadline=None)
    def test_consensus_vs_controversial_partition(
        self, n_models, n_samples, n_features, consensus_threshold, controversy_threshold
    ):
        """
        Property 16: Consensus vs controversial features partition
        
        For any agreement analysis, consensus_features and controversial_features 
        SHALL be disjoint sets.
        
        **Validates: Requirements 4.2, 4.3**
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        # Ensure thresholds don't overlap
        assume(consensus_threshold > controversy_threshold)
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        aggregator = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        aggregator.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        result = aggregator.agreement_analysis(
            consensus_threshold=consensus_threshold,
            controversy_threshold=controversy_threshold
        )
        
        # Convert to sets for comparison
        consensus_set = set(result.consensus_features)
        controversial_set = set(result.controversial_features)
        
        # Verify disjoint: no feature should be in both sets
        intersection = consensus_set & controversial_set
        assert len(intersection) == 0, \
            f"Features in both consensus and controversial: {intersection}"
        
        # Verify all features in consensus have stability >= consensus_threshold
        feature_names = result.feature_names or [f"feature_{i}" for i in range(n_features)]
        for feat in result.consensus_features:
            f_idx = feature_names.index(feat)
            stability = result.stability_scores[f_idx]
            assert stability >= consensus_threshold, \
                f"Consensus feature {feat} has stability {stability} < threshold {consensus_threshold}"
        
        # Verify all features in controversial have stability <= controversy_threshold
        for feat in result.controversial_features:
            f_idx = feature_names.index(feat)
            stability = result.stability_scores[f_idx]
            assert stability <= controversy_threshold, \
                f"Controversial feature {feat} has stability {stability} > threshold {controversy_threshold}"
        
        # Verify stability scores are in valid range [0, 1]
        for f_idx in range(n_features):
            stability = result.stability_scores[f_idx]
            assert 0 <= stability <= 1, \
                f"Stability score for feature {f_idx} out of bounds: {stability}"



class TestConsensusAggregatorRoundTripProperties:
    """Property tests for ConsensusAggregator round-trip serialization."""
    
    @given(
        n_models=st.integers(min_value=2, max_value=3),
        n_samples=st.integers(min_value=50, max_value=100),
        n_features=st.integers(min_value=3, max_value=5)
    )
    @settings(max_examples=100, deadline=None)
    def test_consensus_aggregator_round_trip(self, n_models, n_samples, n_features, tmp_path_factory):
        """
        Property 26: ConsensusAggregator round-trip
        
        For any ConsensusResult, saving then loading SHALL produce an 
        equivalent result object.
        
        **Validates: Requirements 8.2, 8.3**
        """
        import tempfile
        import os
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        np.random.seed(42)
        
        # Generate test data
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        # Select model classes
        all_models = [
            RandomForestClassifier,
            LogisticRegression,
            DecisionTreeClassifier
        ]
        model_classes = all_models[:n_models]
        
        model_params = [
            {'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            {'random_state': 42, 'max_iter': 200},
            {'random_state': 42, 'max_depth': 3}
        ][:n_models]
        
        # Create and fit original aggregator
        original = ConsensusAggregator(n_bootstrap=10, random_state=42)
        
        original.fit(
            model_classes=model_classes,
            X=X,
            y=y,
            model_params=model_params,
            importance_method='permutation'
        )
        
        # Compute consensus result before saving
        original_result = original.consensus_importance()
        
        # Save and load
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            filepath = f.name
        
        try:
            original.save(filepath)
            loaded = ConsensusAggregator.load(filepath)
            
            # Verify loaded aggregator state matches original
            assert loaded.meta_method == original.meta_method, \
                f"meta_method mismatch: {loaded.meta_method} != {original.meta_method}"
            
            assert loaded.n_bootstrap == original.n_bootstrap, \
                f"n_bootstrap mismatch: {loaded.n_bootstrap} != {original.n_bootstrap}"
            
            assert loaded.random_state == original.random_state, \
                f"random_state mismatch: {loaded.random_state} != {original.random_state}"
            
            assert loaded.model_names_ == original.model_names_, \
                f"model_names mismatch: {loaded.model_names_} != {original.model_names_}"
            
            assert loaded.n_features_ == original.n_features_, \
                f"n_features mismatch: {loaded.n_features_} != {original.n_features_}"
            
            assert loaded.feature_names_ == original.feature_names_, \
                f"feature_names mismatch"
            
            # Verify per-model importance matches
            for name in original.model_names_:
                assert np.allclose(
                    loaded.per_model_importance_[name],
                    original.per_model_importance_[name]
                ), f"per_model_importance mismatch for {name}"
                
                assert np.allclose(
                    loaded.per_model_ci_[name],
                    original.per_model_ci_[name]
                ), f"per_model_ci mismatch for {name}"
                
                assert np.allclose(
                    loaded.per_model_variance_[name],
                    original.per_model_variance_[name]
                ), f"per_model_variance mismatch for {name}"
            
            # Verify consensus result matches
            loaded_result = loaded.consensus_importance()
            
            assert np.allclose(
                loaded_result.consensus_importance,
                original_result.consensus_importance
            ), "consensus_importance mismatch"
            
            assert np.allclose(
                loaded_result.consensus_ci,
                original_result.consensus_ci
            ), "consensus_ci mismatch"
            
            assert np.allclose(
                loaded_result.heterogeneity_i2,
                original_result.heterogeneity_i2
            ), "heterogeneity_i2 mismatch"
            
            assert np.allclose(
                loaded_result.heterogeneity_q,
                original_result.heterogeneity_q
            ), "heterogeneity_q mismatch"
            
            assert np.allclose(
                loaded_result.heterogeneity_p,
                original_result.heterogeneity_p
            ), "heterogeneity_p mismatch"
            
            assert np.allclose(
                loaded_result.model_weights,
                original_result.model_weights
            ), "model_weights mismatch"
            
            assert loaded_result.high_heterogeneity_warning == original_result.high_heterogeneity_warning, \
                "high_heterogeneity_warning mismatch"
            
        finally:
            # Clean up temp file
            if os.path.exists(filepath):
                os.remove(filepath)
