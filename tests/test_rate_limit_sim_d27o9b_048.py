import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_048 import (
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
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.05).allowed)
        allowed = bucket.try_acquire(0.1)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 2.0)

    def test_retry_after_is_exact_and_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1.0 - 0.3) / 3.0)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(9.0)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        first = limiter.try_acquire(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(9.0)
        denied = limiter.try_acquire(11.0)
        # Need 4 * (1 - f) + 0 + 1 <= 4, i.e. f >= 0.25 -> t = 12.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.try_acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(1.0)
        limiter.try_acquire(2.0)
        denied = limiter.try_acquire(3.0)
        # Next window starts at 10; need 2 * (1 - g) + 1 <= 2, i.e. g >= 0.5 -> t = 15.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(3.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(0.0)
        self.assertEqual(limiter.try_acquire(5.0).remaining, 0.0)
        self.assertTrue(limiter.try_acquire(7.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -5), (math.inf, 1), (1, math.nan), ("3", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=3.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2.0, capacity=2), [0.0, 0.0, 0.0, 0.25, 1.0])
        self.assertIsInstance(report, SimulationReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual(report.total_requests, 5)
        self.assertEqual(report.allowed_count, 3)
        self.assertEqual(report.rejected_count, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertAlmostEqual(report.max_retry_after_s, 0.5)
        self.assertEqual([d.retry_after_s for d in report.decisions if d.allowed], [0.0] * 3)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((report.total_requests, report.rejection_rate, report.max_retry_after_s), (0, 0.0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.4, 1.4, 1.4, 3.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_invalid_traces_fail_closed(self) -> None:
        for trace in ([1.0, 0.5], [0.0, math.nan], [0.0, math.inf], [0.0, "1"], [None]):
            with self.subTest(trace=trace):
                limiter = TokenBucket(1.0, 1.0)
                with self.assertRaises(ValueError):
                    simulate(limiter, trace)
                # Nothing was consumed before the trace was rejected.
                self.assertTrue(limiter.try_acquire(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
