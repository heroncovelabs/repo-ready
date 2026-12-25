import unittest

from repo_ready.rate_limit_sim_d24e1_118 import (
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

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, initial_tokens=0)
        decisions = [bucket.request(round(0.1 * step, 10)) for step in range(10)]
        self.assertFalse(any(d.allowed for d in decisions))
        self.assertTrue(bucket.request(1.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2).request(0.0, cost=3)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2).request(0.0, cost=0)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [0.0] * 10)
        early = limiter.request(61.0)
        self.assertFalse(early.allowed)
        later = limiter.request(66.0)
        self.assertTrue(later.allowed)
        self.assertAlmostEqual(later.remaining, 0.0)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [0.0] * 10)
        denied = limiter.request(30.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 36.0)
        self.assertTrue(limiter.request(30.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [0.0, 0.0, 0.0, 0.0])
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        # estimate = 4 * (1 - f); allowed once 4 * (1 - f) + 1 <= 4, i.e. f = 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_stale_windows_reset(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, float("nan")), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_limiter_history_rejected(self) -> None:
        limiter = SlidingWindowCounter(5, 10)
        limiter.request(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0, 11.0])

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0, float("inf")])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.denied, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)


if __name__ == "__main__":
    unittest.main()
