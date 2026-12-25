import math
import unittest

from repo_ready.rate_limit_sim_d25o5_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        # Ten small steps of 0.1 tokens each must add up to a full token.
        for step in range(1, 10):
            decision = bucket.allow(step * 1.0)
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, step * 0.1)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_matches_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_for_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.allow(0.0, cost=3)
        denied = bucket.allow(0.5, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertEqual(bucket.allow(0.5).retry_after_s, 0.5)

    def test_invalid_parameters(self) -> None:
        invalid = [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1), ("1", 1)]
        for rate, capacity in invalid:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 2.0)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost=cost)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(limiter.allow(5.0).allowed)
        # At t=12.5, 75% of the previous window overlaps: estimate is 7.5.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5)
        self.assertTrue(limiter.allow(12.5).allowed)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.allow(1.0)
        denied = limiter.allow(2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.allow(10.5).allowed)
        self.assertTrue(limiter.allow(2.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(0.0)
        denied = limiter.allow(12.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * 0.8 = 3.2; it must decay to 3.0, i.e. overlap 0.75 at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.allow(12.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).allow(0.0, cost=3)


class TestSimulateTrace(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        # No quota was consumed by the rejected trace.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(1, 1.0), [0.0, math.inf])

    def test_trace_before_limiter_clock_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.allow(10.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [5.0, 6.0])

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 1.5, 1.5, 3.0]
        first = simulate_trace(TokenBucket(2.0, 2.0), trace)
        second = simulate_trace(TokenBucket(2.0, 2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
