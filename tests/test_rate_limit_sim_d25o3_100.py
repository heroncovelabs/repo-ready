import math
import unittest

from repo_ready.rate_limit_sim_d25o3_100 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=3), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertFalse(bucket.try_acquire(0.49).allowed)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_over_many_fractional_steps(self) -> None:
        trace = [i / 3 for i in range(1, 3001)]
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.try_acquire(0.0)
        result = simulate(bucket, trace)
        self.assertEqual(result.rejected, 0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 100.0, 100.0, 100.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True, False])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_accounts_for_previous_window_weight(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.try_acquire(t)
        denied = limiter.try_acquire(4.0)
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.try_acquire(12.4).allowed)
        self.assertTrue(limiter.try_acquire(12.5).allowed)

    def test_retry_after_within_window_when_previous_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.try_acquire(t)
        self.assertTrue(limiter.try_acquire(15.0).allowed)  # 4 * 0.5 + 0 = 2
        self.assertTrue(limiter.try_acquire(15.0).allowed)  # 4 * 0.5 + 1 = 3
        denied = limiter.try_acquire(15.0)  # 4 * 0.5 + 2 = 4
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(15.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(limiter, [0.0, 0.0, 0.0, 5.0, 5.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, True])


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (1, 0.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Fail-closed: the bucket was not mutated by the rejected trace.
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for trace in ([-1.0], [math.nan], [math.inf], ["1.0"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_direct_acquire_rejects_time_going_backwards(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire(2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
