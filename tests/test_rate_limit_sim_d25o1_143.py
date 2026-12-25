import math
import unittest

from repo_ready.rate_limit_sim_d25o1_143 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.decisions[5], Decision(0.0, False, 0.5, 0.0))

    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 8)
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 0.375)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_refill_precision_over_long_trace(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1, initial_tokens=0)
        self.assertFalse(bucket.allow(0.0).allowed)
        result = simulate(bucket, [k * 0.1 for k in range(1, 1001)])
        self.assertEqual(result.rejected, 0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=4, initial_tokens=0)
        bucket.allow(0.0)
        decision = bucket.allow(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.4)
        self.assertAlmostEqual(decision.retry_after_s, 0.15)
        self.assertEqual(bucket.allow(100.0).remaining, 3.0)

    def test_retry_after_is_exact_threshold(self) -> None:
        bucket = TokenBucket(rate_per_s=3, capacity=2)
        bucket.allow(1.0, cost=2)
        denied = bucket.allow(1.0)
        self.assertAlmostEqual(denied.retry_after_s, 1 / 3)
        self.assertFalse(bucket.allow(1.0 + denied.retry_after_s * 0.99).allowed)
        self.assertTrue(bucket.allow(1.0 + denied.retry_after_s).allowed)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.05, 0.3, 0.31, 0.31, 2.0]
        first = simulate(TokenBucket(5, 2), trace)
        second = simulate(TokenBucket(5, 2), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_limit_then_denied(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60), [float(t) for t in range(11)])
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.decisions[9].remaining, 0.0)
        last = result.decisions[10]
        self.assertFalse(last.allowed)
        self.assertAlmostEqual(last.retry_after_s, 56.0)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [0.0] * 10)
        denied = limiter.allow(10.0)
        self.assertAlmostEqual(denied.retry_after_s, 56.0)
        self.assertFalse(limiter.allow(65.9).allowed)
        allowed = limiter.allow(10.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_when_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [0.0] * 10 + [66.0])
        denied = limiter.allow(66.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertTrue(limiter.allow(66.0 + denied.retry_after_s).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [0.0] * 10)
        decision = limiter.allow(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 5 - 1)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [0.0] * 10)
        self.assertEqual(limiter.allow(130.0).remaining, 9.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        for initial in (-1, 6, math.nan):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1, 5, initial_tokens=initial)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-5, 10), (10, -1), (math.inf, 1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.allow(0.0, cost=cost)
            self.assertIsNone(limiter.last_timestamp)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            limiter.allow(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.allow(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(1, 1).allow(bad)

    def test_invalid_trace_leaves_limiter_unchanged(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        bucket.allow(2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 3.0])
        self.assertEqual(bucket.last_timestamp, 2.0)


if __name__ == "__main__":
    unittest.main()
