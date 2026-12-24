import math
import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in report.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_retry_after_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        simulate_trace(bucket, [0.0] * 4)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        allowed = bucket.allow(0.25 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        early = bucket.allow(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001, places=9)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_many_small_steps_accumulates_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        bucket.allow(0.0)
        for step in range(1, 10):
            self.assertFalse(bucket.allow(step * 1.0).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.allow(0.0)
        report = simulate_trace(bucket, [1000.0] * 4)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 1)
        self.assertAlmostEqual(report.max_retry_after_s, 0.1)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        report = simulate_trace(
            SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0]
        )
        self.assertEqual(
            [d.allowed for d in report.decisions], [True, True, True, True, False]
        )
        self.assertEqual([d.remaining for d in report.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(report.rejected, 1)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate_trace(limiter, [0.0, 1.0, 2.0, 3.0])
        denied = limiter.allow(4.0)
        # Next window: 4 * (1 - f) + 1 <= 4 once f >= 0.25, i.e. at t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.allow(12.4).allowed)
        self.assertTrue(limiter.allow(12.5).allowed)

    def test_retry_after_from_previous_window_weight(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate_trace(limiter, [0.0, 1.0, 2.0, 3.0, 12.5])
        denied = limiter.allow(13.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        # 4 * (1 - f) + 1 + 1 <= 4 once f >= 0.5, i.e. at t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.allow(13.0 + denied.retry_after_s).allowed)

    def test_previous_window_forgotten_after_two_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=5.0)
        simulate_trace(limiter, [0.0, 0.0])
        report = simulate_trace(limiter, [10.0, 10.0, 10.0])
        self.assertEqual(report.allowed, 2)
        self.assertEqual(report.rejected, 1)


class TestSimulateTrace(unittest.TestCase):
    def test_empty_trace(self) -> None:
        report = simulate_trace(TokenBucket(1.0, 1.0), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.5, 0.5, 2.0, 2.0, 2.0]
        first = simulate_trace(TokenBucket(2.0, 2), trace)
        second = simulate_trace(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed_without_mutation(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate_trace(limiter, [0.0, 0.0, 1.0, 0.5])
                report = simulate_trace(limiter, [0.0, 0.0])
                self.assertEqual(report.allowed, 2)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, True, "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate_trace(TokenBucket(1.0, 1), [0.0, bad])

    def test_backwards_allow_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.allow(5.0)
                with self.assertRaises(ValueError):
                    limiter.allow(4.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket(self) -> None:
        cases = [
            (0, 1),
            (-1.0, 1),
            (math.nan, 1),
            (math.inf, 1),
            (True, 1),
            (1.0, 0),
            (1.0, -2),
            (1.0, 0.5),
            (1.0, math.inf),
            ("1", 1),
        ]
        for rate, capacity in cases:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_sliding_window_counter(self) -> None:
        cases = [
            (0, 1.0),
            (-3, 1.0),
            (2.5, 1.0),
            (True, 1.0),
            (3, 0),
            (3, -1.0),
            (3, math.nan),
        ]
        for limit, window_s in cases:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window_s)


if __name__ == "__main__":
    unittest.main()
