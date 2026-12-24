import math
import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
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
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(9.9).allowed)
        decision = bucket.allow(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.allow(0.125 + denied.retry_after_s).allowed)

    def test_retry_after_honours_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.allow(0.0, cost=3)
        denied = bucket.allow(1.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.allow(2.0, cost=2).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.25)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # 25% into the next window: estimate = 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_retry_after_within_window_from_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e / 10) + 1 <= 4, i.e. e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(0.0)
        limiter.allow(4.0)
        denied = limiter.allow(6.0)
        self.assertFalse(denied.allowed)
        # Wait 4 s to the boundary, then 2 * (1 - e / 10) + 1 <= 2 needs e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        self.assertTrue(limiter.allow(5.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=2).allow(0.0, cost=cost)
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=2, window_s=1.0).allow(0.0, cost=cost)

    def test_non_monotonic_trace_rejected_before_any_decision(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Fail-closed validation must not have consumed any tokens.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_backwards_timestamp_rejected_by_limiter(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            limiter.allow(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.allow(4.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for value in (math.nan, math.inf, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), [0.0, value])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
