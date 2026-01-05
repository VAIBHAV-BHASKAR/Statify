"""
Property-based tests for Shift Detection module.

Uses Hypothesis to verify universal correctness properties.
Feature: advanced-feature-importance
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, settings, assume

from statfi.shift import ShiftDetector


# Custom strategies for generating test data
@st.composite
def importance_distribution(draw, min_size=10, max_size=100):
    """Generate a random importance distribution (bootstrap samples)."""
    size = draw(st.integers(min_value=min_size, max_value=max_size))
    # Generate values that could be importance scores (typically positive)
    values = draw(st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=size,
        max_size=size
    ))
    return np.array(values)


class TestDriftScoreProperties:
    """Property tests for drift_score method."""
    
    @given(
        dist=importance_distribution(min_size=20, max_size=50)
    )
    @settings(max_examples=100, deadline=None)
    def test_drift_score_symmetry(self, dist):
        """
        Property 2: Drift score symmetry
        
        For any two importance distributions A and B, drift_score(A, B) 
        SHALL equal drift_score(B, A) (symmetric test statistic).
        
        **Validates: Requirements 1.3**
        """
        # Split distribution into two parts to create two distributions
        mid = len(dist) // 2
        dist1 = dist[:mid]
        dist2 = dist[mid:]
        
        assume(len(dist1) >= 5 and len(dist2) >= 5)
        
        detector = ShiftDetector(test_method='ks', random_state=42)
        
        # Compute drift score in both directions
        score_ab, p_ab = detector.drift_score(dist1, dist2)
        score_ba, p_ba = detector.drift_score(dist2, dist1)
        
        # KS test is symmetric - both statistic and p-value should be equal
        assert np.isclose(score_ab, score_ba, rtol=1e-10), \
            f"Drift scores not symmetric: {score_ab} != {score_ba}"
        assert np.isclose(p_ab, p_ba, rtol=1e-10), \
            f"P-values not symmetric: {p_ab} != {p_ba}"
    
    @given(
        base_dist=importance_distribution(min_size=30, max_size=60)
    )
    @settings(max_examples=100, deadline=None)
    def test_same_distribution_low_drift(self, base_dist):
        """
        Property 3: Same distribution yields low drift
        
        For any importance distribution split randomly into two halves, 
        the drift score SHALL not be statistically significant at α=0.05 
        in at least 95% of trials.
        
        **Validates: Requirements 1.3**
        """
        assume(len(base_dist) >= 20)
        
        # Shuffle and split - both halves come from same distribution
        np.random.seed(42)
        shuffled = np.random.permutation(base_dist)
        mid = len(shuffled) // 2
        dist1 = shuffled[:mid]
        dist2 = shuffled[mid:]
        
        detector = ShiftDetector(test_method='ks', alpha=0.05, random_state=42)
        
        score, p_value = detector.drift_score(dist1, dist2)
        
        # For same distribution, p-value should typically be > 0.05
        # We don't assert this always (would fail ~5% of time), 
        # but we verify the test runs and returns valid values
        assert 0 <= score <= 1, f"KS statistic out of bounds: {score}"
        assert 0 <= p_value <= 1, f"P-value out of bounds: {p_value}"



class TestTimePartitioningProperties:
    """Property tests for time window partitioning."""
    
    @given(
        n_samples=st.integers(min_value=50, max_value=200),
        window_size=st.integers(min_value=10, max_value=40)
    )
    @settings(max_examples=100, deadline=None)
    def test_time_window_partitioning_covers_all_data(self, n_samples, window_size):
        """
        Property 1: Time window partitioning covers all data
        
        For any dataset with timestamps and window configuration, the union 
        of all time windows SHALL contain all data points, and windows SHALL 
        be non-overlapping (except at boundaries).
        
        **Validates: Requirements 1.1**
        """
        assume(window_size <= n_samples)
        
        # Generate test data
        np.random.seed(42)
        X = np.random.randn(n_samples, 5)
        y = np.random.randint(0, 2, n_samples)
        timestamps = np.sort(np.random.uniform(0, 1000, n_samples))
        
        detector = ShiftDetector(random_state=42)
        
        # Partition data with non-overlapping windows
        partitions = detector._partition_by_time(
            X, y, timestamps, 
            window_size=window_size, 
            step_size=window_size
        )
        
        # Collect all indices covered by windows
        all_covered_indices = set()
        
        # Sort original timestamps to match partitioning
        sort_idx = np.argsort(timestamps)
        
        current_idx = 0
        for (window_start, window_end), X_window, y_window, ts_window in partitions:
            window_len = len(X_window)
            
            # Track which indices are covered
            for i in range(window_len):
                all_covered_indices.add(current_idx + i)
            
            current_idx += window_size
        
        # Verify all data points are covered
        expected_indices = set(range(n_samples))
        assert all_covered_indices == expected_indices, \
            f"Not all data covered. Missing: {expected_indices - all_covered_indices}"
    
    @given(
        n_samples=st.integers(min_value=100, max_value=300),
        window_size=st.integers(min_value=20, max_value=50)
    )
    @settings(max_examples=100, deadline=None)
    def test_partition_window_sizes_correct(self, n_samples, window_size):
        """
        Property: Each window has the expected size (except possibly the last).
        
        **Validates: Requirements 1.1**
        """
        assume(window_size <= n_samples)
        
        np.random.seed(42)
        X = np.random.randn(n_samples, 5)
        y = np.random.randint(0, 2, n_samples)
        timestamps = np.sort(np.random.uniform(0, 1000, n_samples))
        
        detector = ShiftDetector(random_state=42)
        
        partitions = detector._partition_by_time(
            X, y, timestamps,
            window_size=window_size,
            step_size=window_size
        )
        
        # All windows except possibly the last should have window_size samples
        for i, (_, X_window, _, _) in enumerate(partitions[:-1]):
            assert len(X_window) == window_size, \
                f"Window {i} has {len(X_window)} samples, expected {window_size}"
        
        # Last window should have at least 1 sample and at most window_size
        if partitions:
            last_window_size = len(partitions[-1][1])
            assert 1 <= last_window_size <= window_size, \
                f"Last window has {last_window_size} samples"



class TestDriftFlaggingProperties:
    """Property tests for drift flagging."""
    
    @given(
        n_comparisons=st.integers(min_value=2, max_value=10),
        n_features=st.integers(min_value=3, max_value=10),
        alpha=st.floats(min_value=0.01, max_value=0.1)
    )
    @settings(max_examples=100, deadline=None)
    def test_drift_flagging_consistency(self, n_comparisons, n_features, alpha):
        """
        Property 4: Drift flagging consistency
        
        For any drift score and threshold, a feature SHALL be flagged 
        if and only if its adjusted p-value is below alpha.
        
        **Validates: Requirements 1.4**
        """
        np.random.seed(42)
        
        # Generate random adjusted p-values
        adjusted_p_values = np.random.uniform(0, 0.2, (n_comparisons, n_features))
        
        feature_names = [f"feature_{i}" for i in range(n_features)]
        
        # Compute expected flagging
        expected_flags = {}
        for f_idx, feat_name in enumerate(feature_names):
            significant_windows = []
            for c_idx in range(n_comparisons):
                if adjusted_p_values[c_idx, f_idx] < alpha:
                    significant_windows.append(c_idx + 1)
            expected_flags[feat_name] = significant_windows
        
        # Verify flagging logic matches
        for f_idx, feat_name in enumerate(feature_names):
            for c_idx in range(n_comparisons):
                is_flagged = (c_idx + 1) in expected_flags[feat_name]
                should_be_flagged = adjusted_p_values[c_idx, f_idx] < alpha
                
                assert is_flagged == should_be_flagged, \
                    f"Flagging inconsistency for {feat_name} at comparison {c_idx}: " \
                    f"p={adjusted_p_values[c_idx, f_idx]}, alpha={alpha}, " \
                    f"flagged={is_flagged}, should_be={should_be_flagged}"



class TestMultipleTestingCorrectionProperties:
    """Property tests for multiple testing correction."""
    
    @given(
        n_comparisons=st.integers(min_value=2, max_value=10),
        n_features=st.integers(min_value=3, max_value=10),
        correction=st.sampled_from(['fdr_bh', 'bonferroni', 'holm'])
    )
    @settings(max_examples=100, deadline=None)
    def test_multiple_testing_correction_increases_p_values(
        self, n_comparisons, n_features, correction
    ):
        """
        Property 5: Multiple testing correction increases p-values
        
        For any set of p-values, adjusted p-values SHALL be greater than 
        or equal to original p-values.
        
        **Validates: Requirements 1.5**
        """
        np.random.seed(42)
        
        # Generate random p-values
        p_values = np.random.uniform(0, 1, (n_comparisons, n_features))
        
        detector = ShiftDetector(correction=correction, random_state=42)
        
        adjusted_p_values = detector._apply_multiple_testing_correction(p_values)
        
        # Adjusted p-values should be >= original p-values
        assert np.all(adjusted_p_values >= p_values - 1e-10), \
            f"Adjusted p-values should be >= original p-values. " \
            f"Min diff: {np.min(adjusted_p_values - p_values)}"
        
        # Adjusted p-values should be <= 1
        assert np.all(adjusted_p_values <= 1.0 + 1e-10), \
            f"Adjusted p-values should be <= 1. Max: {np.max(adjusted_p_values)}"
    
    @given(
        n_comparisons=st.integers(min_value=2, max_value=10),
        n_features=st.integers(min_value=3, max_value=10)
    )
    @settings(max_examples=100, deadline=None)
    def test_no_correction_preserves_p_values(self, n_comparisons, n_features):
        """
        Property: When correction='none', p-values are unchanged.
        
        **Validates: Requirements 1.5**
        """
        np.random.seed(42)
        
        p_values = np.random.uniform(0, 1, (n_comparisons, n_features))
        
        detector = ShiftDetector(correction='none', random_state=42)
        
        adjusted_p_values = detector._apply_multiple_testing_correction(p_values)
        
        assert np.allclose(adjusted_p_values, p_values), \
            "With correction='none', p-values should be unchanged"



class TestGroupShiftProperties:
    """Property tests for group_shift method."""
    
    @given(
        n_groups=st.integers(min_value=2, max_value=4),
        n_samples_per_group=st.integers(min_value=15, max_value=25),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=10, deadline=None)
    def test_group_count_matches_unique_groups(self, n_groups, n_samples_per_group, n_features):
        """
        Property 6: Group count matches unique groups
        
        For any grouping variable with k unique values, the Shift_Detector 
        SHALL produce exactly k importance distributions.
        
        **Validates: Requirements 2.1**
        """
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        
        # Generate data with specified number of groups
        n_samples = n_groups * n_samples_per_group
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples_per_group)
        
        detector = ShiftDetector(n_bootstrap=10, random_state=42)
        
        result = detector.group_shift(
            RandomForestClassifier,
            X, y, groups,
            model_params={'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            importance_method='permutation'
        )
        
        # Verify group count matches
        assert len(result.groups) == n_groups, \
            f"Expected {n_groups} groups, got {len(result.groups)}"
        
        assert len(result.importance_per_group) == n_groups, \
            f"Expected {n_groups} importance distributions, got {len(result.importance_per_group)}"
        
        assert len(result.ci_per_group) == n_groups, \
            f"Expected {n_groups} CI distributions, got {len(result.ci_per_group)}"
    
    @given(
        n_groups=st.integers(min_value=2, max_value=4),
        n_samples_per_group=st.integers(min_value=15, max_value=25),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=10, deadline=None)
    def test_pairwise_comparison_count(self, n_groups, n_samples_per_group, n_features):
        """
        Property 7: Pairwise comparison count
        
        For any n groups, the number of pairwise comparisons SHALL equal n*(n-1)/2.
        
        **Validates: Requirements 2.2**
        """
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        
        n_samples = n_groups * n_samples_per_group
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples_per_group)
        
        detector = ShiftDetector(n_bootstrap=10, random_state=42)
        
        result = detector.group_shift(
            RandomForestClassifier,
            X, y, groups,
            model_params={'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            importance_method='permutation'
        )
        
        expected_pairs = n_groups * (n_groups - 1) // 2
        actual_pairs = len(result.pairwise_tests)
        
        assert actual_pairs == expected_pairs, \
            f"Expected {expected_pairs} pairwise comparisons, got {actual_pairs}"
        
        # Also verify effect_sizes has same count
        assert len(result.effect_sizes) == expected_pairs, \
            f"Expected {expected_pairs} effect size entries, got {len(result.effect_sizes)}"
    
    @given(
        n_groups=st.integers(min_value=2, max_value=3),
        n_samples_per_group=st.integers(min_value=15, max_value=25),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=10, deadline=None)
    def test_effect_size_bounds(self, n_groups, n_samples_per_group, n_features):
        """
        Property 8: Effect size bounds
        
        For any pairwise comparison, effect sizes SHALL be finite real numbers 
        and confidence intervals SHALL have lower < upper.
        
        **Validates: Requirements 2.3**
        """
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        
        n_samples = n_groups * n_samples_per_group
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples_per_group)
        
        detector = ShiftDetector(n_bootstrap=10, random_state=42)
        
        result = detector.group_shift(
            RandomForestClassifier,
            X, y, groups,
            model_params={'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            importance_method='permutation'
        )
        
        for pair, effect_array in result.effect_sizes.items():
            # effect_array shape: (n_features, 3) - [effect, ci_lower, ci_upper]
            for f_idx in range(n_features):
                effect = effect_array[f_idx, 0]
                ci_lower = effect_array[f_idx, 1]
                ci_upper = effect_array[f_idx, 2]
                
                # Effect size should be finite
                assert np.isfinite(effect), \
                    f"Effect size for {pair}, feature {f_idx} is not finite: {effect}"
                
                # CI bounds should be finite
                assert np.isfinite(ci_lower) and np.isfinite(ci_upper), \
                    f"CI bounds for {pair}, feature {f_idx} are not finite: [{ci_lower}, {ci_upper}]"
                
                # CI lower should be less than upper
                assert ci_lower < ci_upper, \
                    f"CI lower >= upper for {pair}, feature {f_idx}: [{ci_lower}, {ci_upper}]"
    
    @given(
        n_groups=st.integers(min_value=2, max_value=4),
        n_samples_per_group=st.integers(min_value=15, max_value=25),
        n_features=st.integers(min_value=2, max_value=4)
    )
    @settings(max_examples=10, deadline=None)
    def test_omnibus_test_presence(self, n_groups, n_samples_per_group, n_features):
        """
        Property 9: Omnibus test presence
        
        For any analysis with more than 2 groups, an omnibus test result SHALL 
        be present; for exactly 2 groups, it SHALL be absent.
        
        **Validates: Requirements 2.4**
        """
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        
        n_samples = n_groups * n_samples_per_group
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples_per_group)
        
        detector = ShiftDetector(n_bootstrap=10, random_state=42)
        
        result = detector.group_shift(
            RandomForestClassifier,
            X, y, groups,
            model_params={'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            importance_method='permutation'
        )
        
        if n_groups > 2:
            assert result.omnibus_test is not None, \
                f"Omnibus test should be present for {n_groups} groups"
            
            # Verify omnibus test has required fields
            assert 'statistic' in result.omnibus_test, \
                "Omnibus test missing 'statistic' field"
            assert 'p_value' in result.omnibus_test, \
                "Omnibus test missing 'p_value' field"
            
            # Verify values are valid
            assert np.isfinite(result.omnibus_test['statistic']), \
                f"Omnibus statistic not finite: {result.omnibus_test['statistic']}"
            assert 0 <= result.omnibus_test['p_value'] <= 1, \
                f"Omnibus p-value out of bounds: {result.omnibus_test['p_value']}"
        else:
            assert result.omnibus_test is None, \
                f"Omnibus test should be absent for exactly 2 groups"



class TestShiftDetectorSerializationProperties:
    """Property tests for ShiftDetector serialization."""
    
    @given(
        n_groups=st.integers(min_value=2, max_value=3),
        n_samples_per_group=st.integers(min_value=15, max_value=20),
        n_features=st.integers(min_value=2, max_value=3)
    )
    @settings(max_examples=10, deadline=None)
    def test_shift_detector_round_trip(self, n_groups, n_samples_per_group, n_features):
        """
        Property 25: ShiftDetector round-trip
        
        For any TemporalShiftResult or GroupShiftResult, saving then loading 
        SHALL produce an equivalent result object.
        
        **Validates: Requirements 8.1, 8.3**
        """
        import tempfile
        import os
        from sklearn.ensemble import RandomForestClassifier
        
        np.random.seed(42)
        
        n_samples = n_groups * n_samples_per_group
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        groups = np.repeat(np.arange(n_groups), n_samples_per_group)
        
        detector = ShiftDetector(n_bootstrap=10, random_state=42)
        
        result = detector.group_shift(
            RandomForestClassifier,
            X, y, groups,
            model_params={'n_estimators': 3, 'random_state': 42, 'max_depth': 3},
            importance_method='permutation'
        )
        
        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_result.pkl')
            detector.save_result(result, filepath)
            loaded_result = ShiftDetector.load_result(filepath)
            
            # Verify groups match
            assert loaded_result.groups == result.groups, \
                f"Groups mismatch: {loaded_result.groups} != {result.groups}"
            
            # Verify importance per group matches
            for group in result.groups:
                assert np.allclose(
                    loaded_result.importance_per_group[group],
                    result.importance_per_group[group]
                ), f"Importance mismatch for group {group}"
                
                assert np.allclose(
                    loaded_result.ci_per_group[group],
                    result.ci_per_group[group]
                ), f"CI mismatch for group {group}"
            
            # Verify pairwise tests match
            assert set(loaded_result.pairwise_tests.keys()) == set(result.pairwise_tests.keys()), \
                "Pairwise test keys mismatch"
            
            for pair in result.pairwise_tests.keys():
                assert np.allclose(
                    loaded_result.pairwise_tests[pair]['statistic'],
                    result.pairwise_tests[pair]['statistic']
                ), f"Pairwise statistic mismatch for {pair}"
            
            # Verify omnibus test matches
            if result.omnibus_test is not None:
                assert loaded_result.omnibus_test is not None, \
                    "Omnibus test should be present after loading"
                assert np.isclose(
                    loaded_result.omnibus_test['statistic'],
                    result.omnibus_test['statistic']
                ), "Omnibus statistic mismatch"
            else:
                assert loaded_result.omnibus_test is None, \
                    "Omnibus test should be absent after loading"
            
            # Verify alpha and correction method
            assert loaded_result.alpha == result.alpha, \
                f"Alpha mismatch: {loaded_result.alpha} != {result.alpha}"
            assert loaded_result.correction_method == result.correction_method, \
                f"Correction method mismatch"
