import math
import unittest

from repo_ready.rate_limit_sim_d25o1_080 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 8)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 3 / 8)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.allow(float(step)).allowed)
        # Ten 0.1-token refills accumulate to one token despite float rounding.
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0, cost=3)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0, cost=1.5)
        denied = bucket.allow(0.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5 / 4.0)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.allow(denied.retry_after_s, cost=2).allowed)

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.allow(0.0)
        bucket.allow(0.5)
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost=cost)
        self.assertEqual(bucket.tokens, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.denied, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.allow(t).allowed)
        # At 15.0 half of the previous window overlaps: estimate is 4 * 0.5 = 2.
        decision = limiter.allow(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.allow(t)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.allow(t)
        denied = limiter.allow(4.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.allow(12.4).allowed)
        self.assertTrue(limiter.allow(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_for_full_limit_cost(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=5)
        limiter.allow(0.0, cost=2)
        denied = limiter.allow(1.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertTrue(limiter.allow(10.0, cost=2).allowed)

    def test_stale_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.allow(0.5)
        decision = limiter.allow(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -0.5), (math.inf, 1), (1, math.nan), (1, None)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).allow(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.2, 1.7, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        stats = simulate(SlidingWindowCounter(limit=1, window_s=1), []).stats
        self.assertEqual((stats.total, stats.denied, stats.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 3.0)

    def test_invalid_timestamps(self) -> None:
        for trace in ([math.nan], [math.inf], ["1.0"], [False]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1), trace)

    def test_limiter_rejects_time_going_backwards(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1)
        limiter.allow(5.0)
        with self.assertRaises(ValueError):
            limiter.allow(4.9)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0, 6.0])


if __name__ == "__main__":
    unittest.main()
