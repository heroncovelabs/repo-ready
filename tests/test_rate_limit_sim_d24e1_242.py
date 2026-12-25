import unittest

from repo_ready.rate_limit_sim_d24e1_242 import (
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
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        # Ten 0.1-token refills accumulate float error but must still yield one token.
        for step in range(1, 10):
            self.assertFalse(bucket.allow(step * 1.0).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.allow(0.125 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).allow(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.denied, 2)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At 12.5 s the previous window counts 4 * 0.75 = 3, leaving room for 1.
        first = limiter.allow(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        limiter.allow(12.5)
        denied = limiter.allow(12.5)
        # Needs 4 * (1 - e / 10) + 1 + 1 <= 4, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(4.0)
        limiter.allow(4.0)
        denied = limiter.allow(4.0)
        # Wait 6 s for the next window, then until 2 * (1 - e / 10) + 1 <= 2, e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_stale_windows_reset(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        decision = limiter.allow(2.0)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.5), (1, float("nan")), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).allow(0.0, cost=3)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_trace_before_previous_requests_rejected(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.allow(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.allow(4.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in [float("nan"), float("inf"), "1.0", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1.0), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.denied, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)


if __name__ == "__main__":
    unittest.main()
