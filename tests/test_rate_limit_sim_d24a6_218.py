import math
import unittest

from repo_ready.rate_limit_sim_d24a6_218 import (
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
        self.assertEqual(result.longest_rejection_streak, 2)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.allow(0.0).allowed)
        decision = bucket.allow(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.allow(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(1000.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.allow(1.0).allowed)
        denied = bucket.allow(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(1.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.allow(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.allow(1.0, cost=3).allowed)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.1, 0.1, 0.7, 2.0, 2.0]
        first = simulate(TokenBucket(3.0, 2), trace)
        second = simulate(TokenBucket(3.0, 2), trace)
        self.assertEqual(first, second)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=-1)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1, 2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.allow(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.9)
        for bad in (math.nan, math.inf, None):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    bucket.allow(bad)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.allow(5.0).allowed)
        # At t=12.5 the previous window still counts 75%: 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e / 10) + 1 <= 4  ->  e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(3.0)
        limiter.allow(3.0)
        denied = limiter.allow(4.0)
        self.assertFalse(denied.allowed)
        # Wait 6 s to t=10, then 2 * (1 - e / 10) + 1 <= 2  ->  e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.allow(0.0).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).allow(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_without_mutation(self) -> None:
        bucket = TokenBucket(1, 3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        result = simulate(bucket, [0.0, 0.0, 0.0])
        self.assertEqual(result.allowed, 3)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(5, 1.0)
        limiter.allow(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0, 11.0])
        self.assertEqual(limiter.last_timestamp, 10.0)

    def test_non_numeric_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0, "1"])  # type: ignore[list-item]

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
