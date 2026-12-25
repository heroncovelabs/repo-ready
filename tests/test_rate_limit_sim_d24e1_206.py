import math
import unittest

from repo_ready.rate_limit_sim_d24e1_206 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 3)
        self.assertEqual(result.total_requests, 8)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        ts = 0.0
        for _ in range(30):
            ts += 0.1
            decision = bucket.acquire(ts)
            self.assertTrue(decision.allowed, ts)
            self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_partial_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertFalse(bucket.acquire(0.1 + denied.retry_after_s - 1e-3).allowed)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10)
        self.assertTrue(bucket.acquire(0.0, cost=7).allowed)
        denied = bucket.acquire(0.0, cost=5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected_count, 2)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=15 half of the previous window overlaps: estimate is 2.
        first = limiter.acquire(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        limiter.acquire(15.0)
        limiter.acquire(15.0)
        denied = limiter.acquire(15.0)
        # Need 4 * (1 - f) + 2 + 1 <= 4, i.e. f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.acquire(17.4).allowed)
        self.assertTrue(limiter.acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [1.0, 1.0])
        denied = limiter.acquire(4.0)
        # Next window starts at 10; need 2 * (1 - f) + 1 <= 2, f >= 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_two_windows_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.25, 1.0, 1.0, 1.0, 1.0]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.max_retry_after_s, max(d.retry_after_s for d in first.decisions))

    def test_non_monotonic_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_trace_earlier_than_limiter_history_rejected(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, "1.0", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_parameters(self) -> None:
        for rate, capacity in ((0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_sliding_window_parameters(self) -> None:
        for limit, window in ((0, 1), (1, 0), (-1, 1), (1, -1), (math.nan, 1), (1, "1")):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=limiter, cost=cost), self.assertRaises(ValueError):
                    limiter.acquire(0.0, cost=cost)
            self.assertIsNone(limiter.last_timestamp)

    def test_decreasing_acquire_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.acquire(1.0)
            with self.subTest(limiter=limiter), self.assertRaises(ValueError):
                limiter.acquire(0.5)
            self.assertEqual(limiter.last_timestamp, 1.0)


if __name__ == "__main__":
    unittest.main()
