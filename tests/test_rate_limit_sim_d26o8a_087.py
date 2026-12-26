import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.allow(float(step)).allowed)
        decision = bucket.allow(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_requests_leave_state_unchanged(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.allow(5.0)
        for timestamp, cost in [(4.0, 1.0), (math.nan, 1.0), (6.0, 0.0), (6.0, 3.0)]:
            with self.subTest(timestamp=timestamp, cost=cost):
                with self.assertRaises(ValueError):
                    bucket.allow(timestamp, cost)
        self.assertEqual(bucket.allow(5.0).remaining, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_limit_then_rejected(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(9.0)
        # At t=12.5 the previous window still weighs 75%: 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(9.0)
        denied = limiter.allow(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.allow(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 15.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_stale_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.allow(0.5).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in [(0, 1.0), (-3, 1.0), (1, 0.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window_s)
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            limiter.allow(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before any request is applied.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)
        self.assertEqual([d.retry_after_s for d in result.decisions], [0.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
