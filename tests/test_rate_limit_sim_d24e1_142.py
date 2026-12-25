import math
import unittest

from repo_ready.rate_limit_sim_d24e1_142 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        partial = bucket.request(3.0)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.3, places=12)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 1.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        denied = bucket.request(0.25, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s, cost=2.0).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60.0), [float(t) for t in range(12)])
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        for t in range(10):
            limiter.request(float(t))
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # The next window opens at 60 s and 10 % of it must elapse before the
        # weighted previous count (10 * 0.9) leaves room for one request.
        self.assertAlmostEqual(denied.retry_after_s, 56.0)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        for _ in range(10):
            limiter.request(0.0)
        denied = limiter.request(60.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(limiter.request(65.0).allowed)
        self.assertTrue(limiter.request(66.0).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        # Estimated load is 4 * 0.5 + 0 before this request.
        self.assertAlmostEqual(decision.remaining, 7.0)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3.0), [0.0] * 5 + [2.0])
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 1.7, 1.7, 1.7, 4.2]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-5, 1), (1, -1.0), (math.nan, 1), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.request(0.0, cost=cost)

    def test_backwards_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(4.999)

    def test_non_finite_timestamp_rejected(self) -> None:
        for value in (math.nan, math.inf, "0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(1.0, 1.0).request(value)

    def test_non_monotonic_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
