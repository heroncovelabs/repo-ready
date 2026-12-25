import math
import unittest

from repo_ready.rate_limit_sim_d25o3_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.check(0.0)
        bucket.check(0.0)
        self.assertFalse(bucket.check(0.05).allowed)
        decision = bucket.check(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)
        self.assertAlmostEqual(bucket.check(0.13).remaining, 0.3, places=9)

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.check(0.0)
        self.assertEqual(bucket.check(1000.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.check(0.0)
        denied = bucket.check(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.check(0.2 + denied.retry_after_s).allowed)

    def test_sustained_rate_is_bounded(self) -> None:
        trace = [i * 0.1 for i in range(100)]
        result = simulate(TokenBucket(rate_per_s=5.0, capacity=1), trace)
        self.assertEqual(result.allowed, 50)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)
        self.assertAlmostEqual(result.max_retry_after_s, 0.1)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_is_absorbed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.1, 0.2, 0.3, 0.4])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(5.0)
        # 75% of the previous window still overlaps: estimate 3, one slot left.
        decision = limiter.check(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.check(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(5.0)
        limiter.check(12.5)
        denied = limiter.check(13.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - e/10) + 1 + 1 <= 4, i.e. e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.check(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.check(0.0)
        limiter.check(0.0)
        denied = limiter.check(0.25)
        self.assertFalse(denied.allowed)
        # Next window starts at 1.0; 2 * (1 - e) <= 1 needs e >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.25)
        self.assertTrue(limiter.check(0.25 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.check(0.0)
        self.assertTrue(limiter.check(5.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.inf, 1), (math.nan, 1), (1, 0), (1, 0.5), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-2, 1.0), (1.5, 1.0), (True, 1.0), (1, 0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_fails_before_consuming_quota(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.check(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for trace in ([math.nan], [math.inf], [None], ["0"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_direct_check_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            limiter.check(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.check(4.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
