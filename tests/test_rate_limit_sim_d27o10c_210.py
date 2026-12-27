import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_210 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[0].remaining, 4.0)
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_denied_decision_reports_fields(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.0)
        self.assertIsInstance(denied, Decision)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.timestamp, 0.0)
        self.assertEqual(denied.remaining, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=10.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.4).allowed)
        d = bucket.try_acquire(0.5)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0, initial_tokens=0.0)
        d = bucket.try_acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 2.0)

    def test_partial_refill_remaining(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0, initial_tokens=1.0)
        d = bucket.try_acquire(0.25)  # 1 + 0.25*4 = 2 tokens, spend 1
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after_for_single_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.4)
        self.assertTrue(bucket.try_acquire(0.1 + d.retry_after_s).allowed)

    def test_retry_after_for_larger_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0, initial_tokens=1.0)
        d = bucket.try_acquire(0.0, cost=3.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.0)
        self.assertEqual(d.remaining, 1.0)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_cost_exceeding_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_invalid_parameters(self) -> None:
        bad_numbers = [0, -1.0, float("nan"), float("inf"), True, "1", None]
        for bad in bad_numbers:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=-1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2.0, start_time=math.nan)
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for bad_time in (math.nan, math.inf, True, None):
            with self.subTest(timestamp=bad_time):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(bad_time)
        for bad_cost in (0.0, -1.0, math.nan):
            with self.subTest(cost=bad_cost):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(0.0, cost=bad_cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_retry_after_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            self.assertTrue(window.try_acquire(t).allowed)
        d = window.try_acquire(3.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 7.0)
        self.assertFalse(window.try_acquire(9.9).allowed)
        self.assertTrue(window.try_acquire(10.0).allowed)

    def test_window_slides_and_denied_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertTrue(window.try_acquire(0.5).allowed)
        self.assertFalse(window.try_acquire(0.6).allowed)
        self.assertTrue(window.try_acquire(1.0).allowed)  # t=0 expired
        self.assertFalse(window.try_acquire(1.2).allowed)  # 0.5 and 1.0 active

    def test_non_monotonic_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(2.0)
        with self.assertRaises(ValueError):
            window.try_acquire(1.0)

    def test_invalid_parameters(self) -> None:
        for bad_limit in (0, -1, 1.5, True, None, "2"):
            with self.subTest(limit=bad_limit):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad_limit, window_s=1.0)
        for bad_window in (0.0, -1.0, math.nan, math.inf, True):
            with self.subTest(window=bad_window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad_window)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.try_acquire(math.nan)


class TestSimulateTrace(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        report = simulate_trace(bucket, [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 1)
        self.assertAlmostEqual(report.rejection_rate, 0.25)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)
        self.assertEqual(len(report.decisions), 4)
        self.assertFalse(report.decisions[2].allowed)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=5.0)
        report = simulate_trace(window, [0.0, 1.0, 2.0, 5.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertAlmostEqual(report.decisions[2].retry_after_s, 3.0)

    def test_empty_trace(self) -> None:
        report = simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(report.allowed, 0)
        self.assertEqual(report.rejected, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)
        self.assertEqual(report.decisions, ())

    def test_non_monotonic_trace_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])

    def test_non_finite_trace_rejected(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_trace(window, [0.0, math.inf])

    def test_bursty_trace_end_to_end(self) -> None:
        trace = bursty_trace(burst_size=4, num_bursts=2, burst_interval_s=10.0)
        bucket = TokenBucket(rate_per_s=0.1, capacity=2.0)
        report = simulate_trace(bucket, trace)
        # Burst 1: 2 absorbed, 2 denied. Burst 2 at t=10 refills exactly 1 token.
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 5)
        self.assertEqual(report.decisions[4].allowed, True)


class TestBurstyTrace(unittest.TestCase):
    def test_shape_and_values(self) -> None:
        trace = bursty_trace(
            burst_size=3, num_bursts=2, burst_interval_s=2.0, intra_gap_s=0.5, start_s=1.0
        )
        self.assertEqual(trace, [1.0, 1.5, 2.0, 3.0, 3.5, 4.0])

    def test_single_request_bursts(self) -> None:
        self.assertEqual(bursty_trace(1, 3, 1.0), [0.0, 1.0, 2.0])

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            bursty_trace(0, 1, 1.0)
        with self.assertRaises(ValueError):
            bursty_trace(1, 0, 1.0)
        with self.assertRaises(ValueError):
            bursty_trace(True, 1, 1.0)
        with self.assertRaises(ValueError):
            bursty_trace(1, 1, 0.0)
        with self.assertRaises(ValueError):
            bursty_trace(1, 1, 1.0, intra_gap_s=-0.1)
        with self.assertRaises(ValueError):
            bursty_trace(1, 1, 1.0, start_s=math.nan)
        with self.assertRaises(ValueError):
            bursty_trace(3, 1, 1.0, intra_gap_s=1.0)  # bursts would overlap


if __name__ == "__main__":
    unittest.main()
