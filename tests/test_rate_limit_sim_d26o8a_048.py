import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.attempt(0.0).allowed)
        denied = bucket.attempt(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertFalse(bucket.attempt(0.49).allowed)
        self.assertTrue(bucket.attempt(0.5).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.attempt(0.0).allowed)
        almost = bucket.attempt(9.99)
        self.assertFalse(almost.allowed)
        self.assertAlmostEqual(almost.retry_after_s, 0.01)
        self.assertTrue(bucket.attempt(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        result = simulate(bucket, [0.0, 1000.0, 1000.0, 1000.0, 1000.0])
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.denied, 1)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.attempt(1.0)
        denied = limiter.attempt(1.0)
        self.assertAlmostEqual(denied.retry_after_s, 11.5)
        self.assertFalse(limiter.attempt(12.4).allowed)
        self.assertTrue(limiter.attempt(12.5).allowed)

    def test_retry_after_when_previous_window_decaying(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.attempt(1.0)
        self.assertTrue(limiter.attempt(12.5).allowed)
        denied = limiter.attempt(12.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.attempt(15.0).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [0.0, 0.0, 5.0, 5.0])
        self.assertEqual(result.denied, 0)
        self.assertEqual(result.rejection_rate, 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.inf, 1), (math.nan, 1), (1, 0), (1, -2), (1, 0.5), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.attempt(0.0).allowed)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [bad])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.attempt(5.0)
        with self.assertRaises(ValueError):
            limiter.attempt(4.0)


if __name__ == "__main__":
    unittest.main()
