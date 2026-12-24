import math
import unittest

from repo_ready.rate_limit_sim_d24a6_181 import (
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

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.05).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertAlmostEqual(bucket.acquire(0.125).remaining, 0.25)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.7, 0.7, 2.0]
        first = simulate(TokenBucket(1.5, 2), trace)
        second = simulate(TokenBucket(1.5, 2), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=15 the previous window still weighs 50%: estimate 2.
        first = limiter.acquire(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(12.0)
        # Estimate 4*0.8 = 3.2; need 4*overlap + 1 <= 4 -> overlap 0.75 at t=12.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertAlmostEqual(denied.remaining, 0.8)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        denied = limiter.acquire(4.0)
        # Next window: 2*overlap + 1 <= 2 -> overlap 0.5 at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 0.4, 2.5]
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0), trace)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.3)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (1, 0.5),
                               (math.inf, 1), (1, math.nan), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (0.5, 1), (1, 0), (1, -1), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_rejected_before_mutation(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_backwards_acquire_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
