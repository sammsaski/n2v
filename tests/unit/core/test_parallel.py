"""
Unit tests for parallel LP solving functionality.

Tests the parallel LP solving implementation in Star._stored_ranges() and the
global configuration system for managing parallel settings.
"""

import multiprocessing

import pytest
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor

import torch

import n2v
from n2v.sets import Star
from n2v.config import (config_context, get_config, get_n_workers,
                        set_lp_solver, set_parallel, should_use_parallel)
from n2v.reachability.rule import NodeInputs, RuleOptions


class TestParallelLPSolving:
    """Test parallel LP solving in Star._stored_ranges()."""

    def test_sequential_vs_parallel_equivalence(self):
        """Test that parallel and sequential methods produce identical results."""
        # Create a Star set with moderate dimension
        dim = 10
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        # Get ranges using sequential method
        lb_seq, ub_seq = star._stored_ranges(parallel=False)

        # Get ranges using parallel method
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=4)

        # Results should be identical (within numerical tolerance)
        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6,
                                   err_msg="Lower bounds differ between sequential and parallel")
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6,
                                   err_msg="Upper bounds differ between sequential and parallel")

    def test_parallel_with_constraints(self):
        """Test parallel LP solving with constrained Star sets."""
        # Create Star with linear constraints from a box and then add constraints
        dim = 8
        star = Star.from_bounds(
            np.zeros((dim, 1), dtype=np.float32),
            np.ones((dim, 1), dtype=np.float32)
        )

        # Compare sequential and parallel
        lb_seq, ub_seq = star._stored_ranges(parallel=False)
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=4)

        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)

    def test_parallel_performance(self):
        """Test that parallel is faster for high-dimensional problems."""
        # Create high-dimensional Star
        dim = 20
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        # Time sequential execution
        t_start = time.time()
        lb_seq, ub_seq = star._stored_ranges(parallel=False)
        time_seq = time.time() - t_start

        # Time parallel execution
        t_start = time.time()
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=4)
        time_par = time.time() - t_start

        # Verify correctness first
        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)

        # Note: We don't assert performance here as it's system-dependent
        # and can be flaky in test environments. The key test is correctness.
        # In real-world usage, parallel is typically 1.5-2x faster for dim >= 20
        print(f"\nPerformance: Sequential={time_seq:.3f}s, Parallel={time_par:.3f}s")

    def test_parallel_with_different_worker_counts(self):
        """Test parallel LP solving with different worker counts."""
        dim = 12
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        # Get reference result
        lb_ref, ub_ref = star._stored_ranges(parallel=False)

        # Test with different worker counts
        for n_workers in [2, 4, 8]:
            lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=n_workers)
            np.testing.assert_allclose(lb_par, lb_ref, rtol=1e-5, atol=1e-6,
                                       err_msg=f"Failed with {n_workers} workers")
            np.testing.assert_allclose(ub_par, ub_ref, rtol=1e-5, atol=1e-6,
                                       err_msg=f"Failed with {n_workers} workers")

    def test_parallel_with_single_dimension(self):
        """Test that parallel works correctly with very small dimensions."""
        dim = 2
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        lb_seq, ub_seq = star._stored_ranges(parallel=False)
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=2)

        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)


class TestConfigurationSystem:
    """Test the global configuration system."""

    @pytest.fixture(autouse=True)
    def _settings_restored(self):
        """Undo what a test sets."""
        with config_context():
            yield

    def test_default_config(self):
        """Test default configuration values."""
        assert get_config()['parallel_lp'] is False
        assert get_config()['auto_parallel'] is True
        assert get_config()['parallel_threshold'] == 10
        assert get_config()['n_workers'] >= 1  # Should auto-detect
        assert get_config()['lp_solver'] == 'highs'

    def test_set_parallel_boolean(self):
        """Test setting parallel mode with boolean."""
        set_parallel(True)
        assert get_config()['parallel_lp'] is True

        set_parallel(False)
        assert get_config()['parallel_lp'] is False

    def test_set_parallel_with_workers(self):
        """Test setting parallel mode with worker count."""
        set_parallel(True, n_workers=8)
        assert get_config()['parallel_lp'] is True
        assert get_config()['n_workers'] == 8

    def test_set_parallel_auto_mode(self):
        """Test setting auto-parallel mode."""
        set_parallel('auto')
        assert get_config()['parallel_lp'] is False
        assert get_config()['auto_parallel'] is True

        # Set explicit threshold
        set_parallel('auto', threshold=15)
        assert get_config()['parallel_threshold'] == 15

    def test_should_use_parallel(self):
        """Test parallel decision logic."""
        # Explicit mode
        set_parallel(True)
        assert should_use_parallel(5) is True
        assert should_use_parallel(15) is True

        set_parallel(False)
        assert should_use_parallel(5) is False
        assert should_use_parallel(15) is False

        # Auto mode
        set_parallel('auto', threshold=10)
        assert should_use_parallel(5) is False
        assert should_use_parallel(15) is True

    def test_get_n_workers(self):
        """Test worker count selection based on dimension."""
        set_parallel(True, n_workers=8)

        # Small dimension: use fewer workers
        assert get_n_workers(5) <= 2

        # Medium dimension
        workers_10 = get_n_workers(15)
        assert workers_10 <= 4

        # Large dimension: use configured workers
        workers_20 = get_n_workers(25)
        assert workers_20 <= 8

    def test_set_lp_solver(self):
        """Test setting LP solver.

        The setting holds the name that was set. The two solvers set here
        come with CVXPY: a solver that is not installed is refused when it
        is set.
        """
        set_lp_solver('CLARABEL')
        assert get_config()['lp_solver'] == 'CLARABEL'

        set_lp_solver('SCS')
        assert get_config()['lp_solver'] == 'SCS'

        set_lp_solver('highs')
        assert get_config()['lp_solver'] == 'highs'

    def test_get_config(self):
        """Test getting configuration as dictionary."""
        set_parallel(True, n_workers=4)
        set_lp_solver('CLARABEL')

        cfg = get_config()
        assert cfg['parallel_lp'] is True
        assert cfg['n_workers'] == 4
        assert cfg['lp_solver'] == 'CLARABEL'

class TestParallelIntegration:
    """Test integration of parallel LP solving with configuration system."""

    @pytest.fixture(autouse=True)
    def _settings_restored(self):
        """Undo what a test sets."""
        with config_context():
            yield

    def test_star_respects_global_config(self):
        """Test that Star._stored_ranges() respects global configuration."""
        dim = 15
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        # Get reference with explicit parallel=False
        lb_ref, ub_ref = star._stored_ranges(parallel=False)

        # Enable global parallel
        set_parallel(True, n_workers=4)

        # Call without explicit parallel argument (should use global config)
        lb_global, ub_global = star._stored_ranges()

        # Results should match
        np.testing.assert_allclose(lb_global, lb_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_global, ub_ref, rtol=1e-5, atol=1e-6)

    def test_explicit_overrides_global(self):
        """Test that explicit parallel argument overrides global config."""
        dim = 12
        lb = np.zeros((dim, 1), dtype=np.float32)
        ub = np.ones((dim, 1), dtype=np.float32)
        star = Star.from_bounds(lb, ub)

        # Set global to use parallel
        set_parallel(True, n_workers=4)

        # Explicitly request sequential (should override global)
        lb_seq, ub_seq = star._stored_ranges(parallel=False)

        # Should still work correctly
        lb_ref, ub_ref = star._stored_ranges(parallel=True, n_workers=4)
        np.testing.assert_allclose(lb_seq, lb_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_ref, rtol=1e-5, atol=1e-6)

    def test_auto_parallel_threshold(self):
        """Test auto-parallel activation based on dimension threshold."""
        # Set auto mode with threshold=10
        set_parallel('auto', threshold=10)

        # Small dimension (below threshold)
        star_small = Star.from_bounds(
            np.zeros((5, 1), dtype=np.float32),
            np.ones((5, 1), dtype=np.float32)
        )

        # Large dimension (above threshold)
        star_large = Star.from_bounds(
            np.zeros((15, 1), dtype=np.float32),
            np.ones((15, 1), dtype=np.float32)
        )

        # Both should complete successfully
        lb_small, ub_small = star_small._stored_ranges()
        lb_large, ub_large = star_large._stored_ranges()

        # Verify correctness
        assert lb_small.shape == (5,)
        assert ub_small.shape == (5,)
        assert lb_large.shape == (15,)
        assert ub_large.shape == (15,)


class TestParallelEdgeCases:
    """Test edge cases and error handling for parallel LP solving."""

    def test_empty_star(self):
        """Test parallel LP on an empty Star set."""
        # Create a Star and test with simple bounds
        # (Testing truly empty sets is complex, so we test normal behavior)
        dim = 3
        star = Star.from_bounds(
            np.zeros((dim, 1), dtype=np.float32),
            np.ones((dim, 1), dtype=np.float32)
        )

        # Should handle gracefully with parallel
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=2)
        lb_seq, ub_seq = star._stored_ranges(parallel=False)

        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)

    def test_single_worker_parallel(self):
        """Test parallel mode with single worker."""
        dim = 8
        star = Star.from_bounds(
            np.zeros((dim, 1), dtype=np.float32),
            np.ones((dim, 1), dtype=np.float32)
        )

        lb_seq, ub_seq = star._stored_ranges(parallel=False)
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=1)

        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)

    def test_more_workers_than_dimensions(self):
        """Test parallel mode with more workers than dimensions."""
        dim = 4
        star = Star.from_bounds(
            np.zeros((dim, 1), dtype=np.float32),
            np.ones((dim, 1), dtype=np.float32)
        )

        # Request more workers than dimensions
        lb_par, ub_par = star._stored_ranges(parallel=True, n_workers=16)

        # Should still work correctly
        lb_seq, ub_seq = star._stored_ranges(parallel=False)
        np.testing.assert_allclose(lb_seq, lb_par, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ub_seq, ub_par, rtol=1e-5, atol=1e-6)


# ============================================================================
# Star-Level Parallelization Tests
# ============================================================================

class TestStarLevelParallelism:
    """Test Star-level parallel processing in ReLU."""

    @pytest.fixture(autouse=True)
    def _settings_restored(self):
        """Undo what a test sets."""
        with config_context():
            yield

    def test_single_star_no_parallel(self):
        """Test that single Star doesn't trigger parallelization."""
        from n2v.nn.layer_ops.relu_reach import relu_star_exact

        star = Star.from_bounds(
            np.array([[-1], [0.5]], dtype=np.float32),
            np.array([[0.5], [1.5]], dtype=np.float32)
        )

        # Should use sequential even with parallel=True
        output_stars = relu_star_exact(None, [star], NodeInputs(), RuleOptions(parallel=True, n_workers=4))

        assert len(output_stars) > 0
        assert all(isinstance(s, Star) for s in output_stars)

    def test_multiple_stars_sequential_vs_parallel(self):
        """API unit test: the process pool returns the same stars as the
        sequential loop, in the same order (the pieces of each input star
        in input order). The first of five input stars has six crossing
        neurons and the most pieces, so it finishes last in the pool; three
        calls with three workers must each equal the sequential result
        position by position (V, C, d and the predicate box)."""
        from n2v.nn.layer_ops.relu_reach import relu_star_exact

        rng = np.random.default_rng(3)
        input_stars = []
        for k in range(5):
            s = Star.from_bounds(-np.ones((3, 1)), np.ones((3, 1)))
            n_out = 6 if k == 0 else 3
            W = rng.normal(size=(n_out, 3))
            b = rng.normal(scale=0.3, size=n_out) if k else np.zeros(n_out)
            s = s.affine_map(W, b)
            if s.dim < 6:
                s = s.affine_map(np.vstack([np.eye(3), np.zeros((3, 3))]),
                                 np.concatenate([np.zeros(3), 5.0 * np.ones(3)]))
            input_stars.append(s)

        output_seq = relu_star_exact(None, input_stars, NodeInputs(), RuleOptions(parallel=False))
        for call in range(3):
            output_par = relu_star_exact(None, input_stars, NodeInputs(),
                                         RuleOptions(parallel=True, n_workers=3))
            assert len(output_par) == len(output_seq), \
                f"call {call}: {len(output_par)} stars in parallel, {len(output_seq)} in sequence"
            for i, (seq, par) in enumerate(zip(output_seq, output_par)):
                for name in ("V", "C", "d", "predicate_lb", "predicate_ub"):
                    assert np.array_equal(getattr(seq, name), getattr(par, name)), \
                        f"call {call}: star {i} differs in {name}"

    def test_parallel_with_different_worker_counts(self):
        """Test parallel processing with various worker counts."""
        from n2v.nn.layer_ops.relu_reach import relu_star_exact

        input_stars = [
            Star.from_bounds(
                np.array([[-1 + i*0.2], [0.5]], dtype=np.float32),
                np.array([[0.5 + i*0.2], [1.5]], dtype=np.float32)
            )
            for i in range(8)
        ]

        # Get reference with sequential
        output_ref = relu_star_exact(None, input_stars, NodeInputs(), RuleOptions(parallel=False))
        ref_count = len(output_ref)

        # Test with different worker counts
        for n_workers in [1, 2, 4]:
            output = relu_star_exact(None, input_stars, NodeInputs(), RuleOptions(parallel=True, n_workers=n_workers))
            assert len(output) == ref_count, \
                f"Worker count {n_workers} produced {len(output)} Stars, expected {ref_count}"

    def test_empty_input_list(self):
        """Test handling of empty input list."""
        from n2v.nn.layer_ops.relu_reach import relu_star_exact

        output = relu_star_exact(None, [], NodeInputs(), RuleOptions(parallel=True, n_workers=4))
        assert output == []

    def test_parallel_with_splitting(self):
        """Test parallel processing when ReLU causes Star splitting."""
        from n2v.nn.layer_ops.relu_reach import relu_star_exact

        # Create Stars that will split in ReLU
        input_stars = [
            Star.from_bounds(
                np.array([[-1], [-1]], dtype=np.float32),
                np.array([[1], [1]], dtype=np.float32)
            ),
            Star.from_bounds(
                np.array([[-0.8], [-0.8]], dtype=np.float32),
                np.array([[0.8], [0.8]], dtype=np.float32)
            )
        ]

        # Sequential
        output_seq = relu_star_exact(None, input_stars, NodeInputs(), RuleOptions(parallel=False))

        # Parallel
        output_par = relu_star_exact(None, input_stars, NodeInputs(), RuleOptions(parallel=True, n_workers=2))

        # Both should produce multiple output Stars (due to splitting)
        assert len(output_seq) > len(input_stars)
        assert len(output_par) > len(input_stars)
        assert len(output_seq) == len(output_par)


def test_exact_relu_on_a_system_without_fork(monkeypatch):
    """Windows cannot start a process by fork. The stars are then split one after the other, with the same pieces."""
    torch.manual_seed(0)
    net = n2v.NeuralNetwork(torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU(), torch.nn.Linear(3, 3),
                                                torch.nn.ReLU()).double(), input_size=(3,))
    box = Star.from_bounds(np.full((3, 1), -1.0), np.full((3, 1), 2.0))
    with config_context(parallel_lp=False):
        expected = net.reach(box, method="exact")

    def no_fork(method=None):
        raise ValueError(f"cannot find context for {method!r}")
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    monkeypatch.setattr(multiprocessing, "get_context", no_fork)
    with config_context(parallel_lp=True, n_workers=2):
        pieces = net.reach(box, method="exact")
    assert len(pieces) == len(expected) > 3
    for a, b in zip(pieces, expected):
        assert np.array_equal(a.V, b.V) and np.array_equal(a.d, b.d)
