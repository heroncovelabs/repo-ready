import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_200 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        partial = bucket.try_acquire(0.25)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.retry_after_s, 0.25)
        self.assertAlmostEqual(partial.remaining, 0.5)
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=1)
        denied = bucket.try_acquire(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.try_acquire(0.5, cost=3).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        for second in range(10):
            self.assertFalse(bucket.try_acquire(float(second)).allowed)
        allowed = bucket.try_acquire(10.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 2.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=2, initial_tokens=3)
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=cost)

    def test_rejects_backwards_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:4]], [3.0, 2.0, 1.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.try_acquire(9.0)
        denied = limiter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        allowed = limiter.try_acquire(12.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.try_acquire(0.0)
        denied = limiter.try_acquire(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 12.5)
        self.assertFalse(limiter.try_acquire(12.4).allowed)
        self.assertTrue(limiter.try_acquire(12.5).allowed)

    def test_retry_after_for_full_limit_cost(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.try_acquire(0.0)
        denied = limiter.try_acquire(0.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.try_acquire(2.0, cost=2).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)
        self.assertEqual(limiter.try_acquire(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).try_acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 3.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False, False, True],
        )
        self.assertEqual(result.total_requests, 8)
        self.assertEqual(result.rejected_count, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
