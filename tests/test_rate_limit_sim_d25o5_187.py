import math
import unittest

from repo_ready.rate_limit_sim_d25o5_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        # Ten 1-second steps accumulate 0.1 ten times, which is not exactly 1.0.
        for second in range(1, 10):
            self.assertFalse(bucket.acquire(float(second)).allowed)
        decision = bucket.acquire(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5, 75% of the previous window overlaps: estimate is 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(11.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * (1 - e/10) + 1 <= 4 requires e >= 2.5, i.e. t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - e/10) + 1 <= 2 requires e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (1, 0.0), (1, -1.0), (1, math.nan), ("5", 1.0)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, True, False],
        )
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 1.7, 1.7, 1.8]
        first = simulate(TokenBucket(2.0, 2), trace)
        second = simulate(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
