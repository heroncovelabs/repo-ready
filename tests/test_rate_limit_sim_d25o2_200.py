import math
import unittest

from repo_ready.rate_limit_sim_d25o2_200 import (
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

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.2 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=0)
        denied = bucket.acquire(0.0, cost=6)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_refill_precision_with_drifting_floats(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        times = [round(i * 0.1, 10) for i in range(11)]
        result = simulate(bucket, times)
        self.assertEqual(result.rejected, 0)

    def test_refill_precision_slow_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        early = bucket.acquire(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001, places=9)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        for initial in (-1, 5, "2"):
            with self.subTest(initial=initial):
                with self.assertRaises(ValueError):
                    TokenBucket(1, 2, initial_tokens=initial)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1, 2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [1.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(1.0)
        denied = limiter.acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        self.assertFalse(limiter.acquire(10.5).allowed)
        allowed = limiter.acquire(1.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_from_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(5.0)
        self.assertTrue(limiter.acquire(12.0).allowed)
        self.assertTrue(limiter.acquire(12.0).allowed)
        denied = limiter.acquire(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertTrue(limiter.acquire(12.0 + denied.retry_after_s).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1), (math.inf, 1), (1, None)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(5, 1.0)
        limiter.acquire(2.0)
        with self.assertRaises(ValueError):
            limiter.acquire(1.9)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 1.0, 3.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, True],
        )
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_invalid_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        for trace in ([0.0, 2.0, 1.0], [0.0, math.nan], [0.0, math.inf], [0.0, "1"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0], cost=0)


if __name__ == "__main__":
    unittest.main()
