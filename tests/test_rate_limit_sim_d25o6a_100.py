import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_100 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        for step in range(1, 11):
            decision = bucket.acquire(step * 0.1)
            self.assertTrue(decision.allowed, f"step {step}")
            self.assertEqual(decision.remaining, 0.0)

    def test_partial_refill_is_not_enough(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        result = simulate(TokenBucket(rate=100.0, capacity=3), [0.0, 1000.0, 1000.0, 1000.0, 1000.0])
        self.assertEqual(result.decisions[1].remaining, 2.0)
        self.assertFalse(result.decisions[4].allowed)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(rate=1.0, capacity=1).acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(ts).allowed)
        # At 12.5 a quarter of the window has elapsed: estimate = 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_previous_window_dropped_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(2.0).remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(ts)
        limiter.acquire(12.5)
        denied = limiter.acquire(13.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 1 <= 3, so f = 0.5, i.e. t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.acquire(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        denied = limiter.acquire(0.5)
        # Next window starts at 1.0; 2 * (1 - f) <= 1 gives f = 0.5, t = 1.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertFalse(limiter.acquire(1.4).allowed)
        self.assertTrue(limiter.acquire(1.5).allowed)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=2), [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.01, 0.02, 0.5, 0.51, 1.7, 1.71, 1.72, 3.0]
        first = simulate(TokenBucket(rate=2.0, capacity=3), trace)
        second = simulate(TokenBucket(rate=2.0, capacity=3), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.nan, 1), (math.inf, 1), (1, 0), (1, -2),
                               (1, 0.5), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0), (1, -1.0),
                              (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_timestamp_before_previous_acquire_rejected(self) -> None:
        for limiter in (TokenBucket(rate=1.0, capacity=1), SlidingWindowCounter(limit=1, window_s=1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)
                with self.assertRaises(ValueError):
                    simulate(limiter, [4.5, 6.0])


if __name__ == "__main__":
    unittest.main()
