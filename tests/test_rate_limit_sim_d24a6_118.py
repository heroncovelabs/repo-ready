import math
import unittest

from repo_ready.rate_limit_sim_d24a6_118 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(9.9)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.99)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_accumulated_float_refill_is_not_lost(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        bucket.request(0.0)
        for ts in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
            self.assertFalse(bucket.request(ts).allowed)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertEqual(denied.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)
        self.assertIsNone(bucket.last_timestamp)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=12.5, 75% of the previous window overlaps: estimate = 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        limiter.request(12.5)
        denied = limiter.request(12.5)
        # Needs 4 * (1 - e / 10) + 1 + 1 <= 4, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(1.0)
        denied = limiter.request(4.0)
        # Wait 6s to the next window, then 2 * (1 - e / 10) + 1 <= 2, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -0.5), (math.inf, 1), (1, "1")]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(2.0)
        with self.assertRaises(ValueError):
            limiter.request(1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, True, False],
        )
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_must_continue_after_limiter_state(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [2.0, 4.0])
        self.assertEqual(limiter.last_timestamp, 3.0)

    def test_invalid_trace_values(self) -> None:
        for trace in ([math.inf], [None], ["1.0"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1.0, capacity=1), trace)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 1.7, 1.75, 4.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
