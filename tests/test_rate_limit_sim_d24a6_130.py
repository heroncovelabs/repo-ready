import math
import unittest

from repo_ready.rate_limit_sim_d24a6_130 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(9.9)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.99)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertFalse(bucket.request(0.1 + denied.retry_after_s - 1e-3).allowed)

    def test_retry_after_request_is_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.05)
        allowed = bucket.request(0.05 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10)
        self.assertEqual(bucket.request(0.0, cost=7).remaining, 3.0)
        denied = bucket.request(0.0, cost=5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still overlaps 75%: 4 * 0.75 = 3.
        first = limiter.request(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        # Need 4 * (1 - offset / 10) <= 3, i.e. offset >= 2.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        # Wait 4s to t=10, then until 2 * (1 - offset / 10) <= 1, i.e. offset 5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_stale_windows_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.5)
        # Window 0 is two windows back at t=2.0 and no longer weighted.
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0]
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertIsInstance(report, SimulationReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, False, True])
        self.assertEqual((report.total, report.allowed, report.rejected), (6, 3, 3))
        self.assertAlmostEqual(report.rejection_rate, 0.5)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.3, 1.7, 1.7, 1.8, 4.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_rates_and_capacities(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (0, -1, math.nan, 3):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=bad)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before any request is applied.
        self.assertEqual(bucket.request(0.0).remaining, 0.0)

    def test_non_finite_or_non_numeric_timestamps(self) -> None:
        for bad in (math.nan, math.inf, "0", None, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)


if __name__ == "__main__":
    unittest.main()
