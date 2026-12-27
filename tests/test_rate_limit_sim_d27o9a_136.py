import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        allowed = bucket.try_acquire(0.25)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=10)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(100.0).remaining, 2.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.5)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(bucket.try_acquire(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate_per_s=2)
        bucket.try_acquire(0.0, cost=4)
        denied = bucket.try_acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), [0.0, 0.0])
        self.assertTrue(all(d.retry_after_s == 0.0 for d in result.decisions))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.7, 1.2, 1.2, 1.2, 5.0]
        first = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.5), trace)
        second = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.5), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.try_acquire(5.0)
        # At t=15 the previous window still covers half the sliding window.
        first = limiter.try_acquire(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        second = limiter.try_acquire(15.0)
        self.assertTrue(second.allowed)
        self.assertFalse(limiter.try_acquire(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.try_acquire(5.0)
        for _ in range(2):
            limiter.try_acquire(15.0)
        denied = limiter.try_acquire(15.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - x / 10) + 2 + 1 <= 4, i.e. x >= 7.5 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.try_acquire(2.0)
        denied = limiter.try_acquire(2.0)
        # Next window starts at 10; need 4 * (1 - x / 10) <= 3 -> x >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertTrue(limiter.try_acquire(2.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)
        decision = limiter.try_acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate_per_s=1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_non_monotonic_trace_rejected_before_applying(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_limiter_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            limiter.try_acquire(5.0)
            with self.assertRaises(ValueError):
                limiter.try_acquire(4.0)


class TestInvalidParameters(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1), ("5", 1)]:
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                TokenBucket(capacity=2, refill_rate_per_s=1).try_acquire(0.0, cost=cost)
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=2, window_s=1).try_acquire(0.0, cost=cost)

    def test_invalid_timestamps(self) -> None:
        for timestamp in (math.nan, math.inf, "1.0", None):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                simulate(TokenBucket(capacity=1, refill_rate_per_s=1), [timestamp])


if __name__ == "__main__":
    unittest.main()
