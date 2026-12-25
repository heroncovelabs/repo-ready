import math
import unittest

from repo_ready.rate_limit_sim_d24e1_193 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 1.0).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        bucket.request(0.0, cost=4)
        denied = bucket.request(1.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_allowed_decisions_have_zero_retry_after(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2), [0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions[:2]], [0.0, 0.0])
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1),
                               (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in [0, -1, 3]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(report.rejected, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 the previous window still weighs 0.5 -> estimate 2.
        decisions = [limiter.request(15.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertAlmostEqual(decisions[0].remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) <= 3, i.e. e >= 2.5 -> wait 0.5 s.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Window ends at 10; then need 2 * (1 - e/10) <= 1, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.5).allowed)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).request(0.0, cost=3)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in [math.nan, math.inf, None, "1"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_request_before_last_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.0)

    def test_invalid_simulation_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0], cost=0)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.25, 0.5, 1.75, 1.75, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
