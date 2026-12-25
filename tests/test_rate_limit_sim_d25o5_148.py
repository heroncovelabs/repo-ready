import unittest

from repo_ready.rate_limit_sim_d25o5_148 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 0.1).allowed)
        # Ten 0.1 s increments sum to slightly less than 1.0 in binary floats.
        self.assertTrue(bucket.request(0.1 * 10).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_matches_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=4)
        self.assertTrue(bucket.request(0.0, cost=3).allowed)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 4.0)
        self.assertEqual(denied.remaining, 1.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(report.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 the previous window weighs 0.5: estimate 2.0, so two more fit.
        self.assertTrue(limiter.request(15.0).allowed)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 0.0, 0.0, 0.0):
            limiter.request(t)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 2 + 1 <= 4 -> f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(6.0)
        denied = limiter.request(8.0)
        self.assertFalse(denied.allowed)
        # Current window rolls over at t=10; then 2 * (1 - f) + 1 <= 2 -> f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertTrue(limiter.request(8.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_two_windows_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (5, 0.0), (5, -1.0), (5, float("nan"))]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_request_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.request(1.0)
        with self.assertRaises(ValueError):
            limiter.request(0.5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_deterministic_and_reports_max_retry_after(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.5, 3.0]
        first = simulate(TokenBucket(1.0, 2), trace)
        second = simulate(TokenBucket(1.0, 2), trace)
        self.assertEqual(first, second)
        self.assertEqual([d.allowed for d in first.decisions], [True, True, False, False, False, True])
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)
        self.assertEqual(first.rejected, 3)


if __name__ == "__main__":
    unittest.main()
