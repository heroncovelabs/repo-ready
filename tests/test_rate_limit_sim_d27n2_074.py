"""Unit tests for repo_ready.rate_limit_sim_d27n2_074."""

from __future__ import annotations

import ast
import math
import pathlib
import unittest

from repo_ready.rate_limit_sim_d27n2_074 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "src"
    / "repo_ready"
    / "rate_limit_sim_d27n2_074.py"
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_burst_remaining_tokens_count_down(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        remaining = [bucket.try_acquire(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_initial_tokens_limit_first_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0, initial_tokens=2.0)
        allowed = [bucket.try_acquire(0.0).allowed for _ in range(3)]
        self.assertEqual(allowed, [True, True, False])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        allowed = [counter.try_acquire(0.5).allowed for _ in range(5)]
        self.assertEqual(allowed, [True] * 4 + [False])

    def test_simulate_burst_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 10.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True],
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)

    def test_simulate_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_tenth_second_give_one_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        t = 0.0
        for _ in range(10):
            t += 0.1
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_refill_rate_point_three_exact(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=10.0, initial_tokens=0.0)
        self.assertAlmostEqual(bucket.tokens_at(10.0), 3.0, places=12)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0, initial_tokens=0.0)
        self.assertEqual(bucket.tokens_at(1000.0), 3.0)

    def test_refill_precision_at_large_timestamp(self) -> None:
        base = 1_234_567.89
        bucket = TokenBucket(
            rate=0.1, capacity=1.0, initial_tokens=0.0, start_time=base
        )
        self.assertTrue(bucket.try_acquire(base + 10.0).allowed)

    def test_sliding_window_boundary_at_exact_window_start(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(0.1).allowed)
        # At t=0.3 the previous window still weighs fully (1 * 1 + 1 > 1).
        self.assertFalse(counter.try_acquire(0.3).allowed)
        self.assertTrue(counter.try_acquire(0.6).allowed)

    def test_sliding_window_estimate_weights_previous_window(self) -> None:
        # limit 10, window 1s: 10 admitted in [0,1); at t=1.5 the previous
        # window still contributes 10 * 0.5 = 5, so 5 more requests fit.
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(0.0).allowed)
        allowed = [counter.try_acquire(1.5).allowed for _ in range(6)]
        self.assertEqual(allowed, [True] * 5 + [False])

    def test_sliding_window_rate_point_three_window_precision(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.1)
        self.assertTrue(counter.try_acquire(0.3).allowed)
        self.assertTrue(counter.try_acquire(0.3).allowed)
        self.assertTrue(counter.try_acquire(0.3).allowed)
        self.assertFalse(counter.try_acquire(0.3).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_is_exact_for_unit_rate(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0, initial_tokens=0.0)
        decision = bucket.try_acquire(0.0)
        self.assertAlmostEqual(decision.retry_after_s, 0.5, places=12)

    def test_request_after_exact_retry_after_is_admitted(self) -> None:
        for rate in (0.3, 1.1, 0.1, 7.7, 1 / 3):
            for base in (0.0, 1_000_000.1, 1_234_567.89, 1e9 + 0.3):
                with self.subTest(rate=rate, base=base):
                    bucket = TokenBucket(
                        rate=rate, capacity=1.0, initial_tokens=0.0, start_time=base
                    )
                    now = base + 0.01
                    decision = bucket.try_acquire(now)
                    self.assertFalse(decision.allowed)
                    self.assertTrue(
                        bucket.try_acquire(now + decision.retry_after_s).allowed
                    )

    def test_sliding_window_request_after_retry_after_is_admitted(self) -> None:
        for base in (0.0, 1_000_000.1, 1e9 + 0.3):
            with self.subTest(base=base):
                counter = SlidingWindowCounter(
                    limit=1, window_s=0.7, start_time=base
                )
                self.assertTrue(counter.try_acquire(base).allowed)
                decision = counter.try_acquire(base + 0.2)
                self.assertFalse(decision.allowed)
                self.assertGreater(decision.retry_after_s, 0.0)
                self.assertTrue(
                    counter.try_acquire(base + 0.2 + decision.retry_after_s).allowed
                )

    def test_sliding_window_retry_after_skips_to_next_window(self) -> None:
        # limit 2, window 1s: two admitted at t=0, then at t=0.5 the estimate
        # 2*(1-0.5)+0+1 > 2 is still too high, so the earliest admit is at 1.5.
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        decision = counter.try_acquire(0.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0, places=12)
        self.assertTrue(counter.try_acquire(1.5).allowed)

    def test_sliding_window_retry_after_when_previous_window_empty(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        decision = counter.try_acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertTrue(counter.try_acquire(0.25 + decision.retry_after_s).allowed)

    def test_denied_decision_reports_remaining_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0, initial_tokens=0.5)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)

    def test_token_bucket_rejects_initial_tokens_out_of_range(self) -> None:
        for tokens in (-0.1, 5.0):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=2.0, initial_tokens=tokens)

    def test_token_bucket_rejects_non_finite_start_time(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start_time=math.nan)

    def test_token_bucket_rejects_cost_above_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)

    def test_token_bucket_rejects_non_positive_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_sliding_window_rejects_non_integer_cost(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for cost in (0, 1.5, True):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                counter.try_acquire(0.0, cost=cost)


class TestMonotonicTraces(unittest.TestCase):
    def test_token_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(1.0)

    def test_token_bucket_rejects_timestamp_before_start(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, start_time=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_sliding_window_rejects_decreasing_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(1.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(math.nan)
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(math.inf)

    def test_simulate_rejects_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5.0), [0.0, 1.0, 0.5])

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [1.0, 1.0])
        self.assertEqual(result.stats.allowed, 2)


class TestDeterminism(unittest.TestCase):
    def test_module_does_not_use_wall_clock(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertFalse(imported & {"time", "datetime", "random", "secrets"})

    def test_simulation_is_repeatable(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.35, 0.9, 1.7, 1.7, 2.2]
        first = simulate(TokenBucket(rate=1.3, capacity=2.0), trace)
        second = simulate(TokenBucket(rate=1.3, capacity=2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
