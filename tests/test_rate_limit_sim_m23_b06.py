import math
import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(9.99).allowed)
        # 0.1 tokens/s accumulated in float steps must still reach exactly one token.
        self.assertTrue(bucket.allow(10.0).allowed)
        bucket.allow(13.0)
        self.assertAlmostEqual(bucket.tokens, 0.3)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_and_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertFalse(bucket.allow(0.1 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).allow(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost)
        self.assertIsNone(bucket.last_timestamp)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual((result.allowed, result.rejected), (3, 2))

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=12.5, 75% of the previous window still overlaps: 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(11.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) <= 3, so f = 0.25 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.allow(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(3.0)
        limiter.allow(3.0)
        denied = limiter.allow(4.0)
        self.assertFalse(denied.allowed)
        # Next window: 2 * (1 - f) <= 1, so f = 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(4.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.allow(0.5).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (1, 0.0), (-3, 1.0), (1, -1.0), (math.inf, 1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        for limiter in (TokenBucket(1.0, 5), SlidingWindowCounter(5, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 2.0, 1.0])
                # No request was applied before the bad timestamp was detected.
                self.assertIsNone(limiter.last_timestamp)

    def test_trace_must_not_precede_limiter_state(self) -> None:
        bucket = TokenBucket(1.0, 5)
        bucket.allow(10.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [9.0, 11.0])
        self.assertEqual(bucket.last_timestamp, 10.0)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (-1.0, math.nan, math.inf, None, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_direct_allow_rejects_time_going_backwards(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.allow(3.0)
        with self.assertRaises(ValueError):
            limiter.allow(2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.31, 1.7, 1.7, 1.7, 1.7, 4.2]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
