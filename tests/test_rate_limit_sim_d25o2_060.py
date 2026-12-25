import math
import unittest

from repo_ready.rate_limit_sim_d25o2_060 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(9.9)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.99)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2.0)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate_per_s=2.0)
        bucket.request(0.0, cost=4)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertEqual(bucket.request(1.5, cost=3).remaining, 0.0)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.0), [0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in result.decisions[:2]], [0.0, 0.0])
        self.assertEqual(result.max_retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [1.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [1.0] * 10)
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        self.assertFalse(limiter.request(10.5).allowed)
        self.assertTrue(limiter.request(1.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_window_as_previous_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [1.0] * 10 + [11.0])
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [0.0] * 10)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (math.inf, 1), (1, math.nan), (True, 1)]:
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (1, math.inf), ("5", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1.0)
        for cost in [0, -1, 3, math.nan]:
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)
        self.assertIsNone(bucket.last_timestamp)

    def test_non_monotonic_trace_rejected_without_state_change(self) -> None:
        for limiter in (TokenBucket(2, 1.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 1.0, 0.5])
                self.assertIsNone(limiter.last_timestamp)

    def test_timestamp_before_previous_request_rejected(self) -> None:
        bucket = TokenBucket(2, 1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [4.5])

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(2, 1.0), [0.0, math.inf])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1.0), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
