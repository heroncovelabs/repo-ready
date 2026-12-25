import math
import unittest

from repo_ready.rate_limit_sim_d25o1_016 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertFalse(bucket.acquire(0.1 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=10)
        bucket.acquire(0.0, cost=10)
        denied = bucket.acquire(0.0, cost=6)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_refill_precision_tolerates_float_drift(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=3)
        self.assertTrue(bucket.acquire(0.4, cost=3).allowed)
        # 0.7 - 0.4 == 0.29999999999999993, which refills just under 3 tokens.
        self.assertTrue(bucket.acquire(0.7, cost=3).allowed)

    def test_fractional_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.05)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.acquire(1.0)
        self.assertTrue(bucket.acquire(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10), [1.0] * 11)
        self.assertEqual(result.allowed, 10)
        self.assertFalse(result.decisions[-1].allowed)
        self.assertEqual(result.decisions[0].remaining, 9.0)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.acquire(1.0)
        denied = limiter.acquire(1.0)
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        self.assertFalse(limiter.acquire(10.9).allowed)
        self.assertTrue(limiter.acquire(11.0).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.acquire(5.0)
        result = simulate(limiter, [12.0, 12.0, 12.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.decisions[-1].retry_after_s, 1.0)
        self.assertTrue(limiter.acquire(13.0).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.5).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), trace)
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 4)
        self.assertAlmostEqual(result.rejection_rate, 4 / 7)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.4, 1.4, 1.41]
        first = simulate(TokenBucket(rate_per_s=3, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=3, capacity=2), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-5, 1), (1, math.nan), ("10", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).acquire(0.0, cost=3)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, bad])

    def test_backwards_timestamp_rejected_by_limiter(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=1), SlidingWindowCounter(limit=1, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)


if __name__ == "__main__":
    unittest.main()
