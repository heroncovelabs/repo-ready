import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_125 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class BurstAbsorptionTests(unittest.TestCase):
    def test_full_bucket_absorbs_capacity_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_burst_is_limited_by_capacity_not_rate(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=3.0)
        report = simulate(bucket, [0.0] * 10)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 7)

    def test_sliding_window_admits_limit_burst_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        report = simulate(window, [1.0] * 6)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False] * 2)

    def test_bucket_recovers_after_idle_period_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        simulate(bucket, [0.0, 0.0, 0.0])
        report = simulate(bucket, [100.0] * 5)
        self.assertEqual(report.allowed, 3)


class RefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1
        d = bucket.try_acquire(t)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0, places=9)

    def test_ten_tenth_second_steps_admit_one_request(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_refill_does_not_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        d = bucket.try_acquire(1000.0)
        self.assertAlmostEqual(d.remaining, 1.0, places=9)

    def test_fractional_rate_0_3_refills_exactly(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(1.0 / 0.3).allowed)

    def test_fractional_rate_1_1_refills_exactly(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        bucket.try_acquire(5.0)
        d = bucket.try_acquire(5.0)
        self.assertFalse(d.allowed)
        self.assertTrue(bucket.try_acquire(5.0 + d.retry_after_s).allowed)

    def test_large_timestamp_refill_is_not_lost_to_rounding(self) -> None:
        start = 1e12 + 0.0137
        bucket = TokenBucket(rate=1.1, capacity=1.0, start_time=start)
        bucket.try_acquire(start)
        d = bucket.try_acquire(start)
        self.assertFalse(d.allowed)
        self.assertTrue(bucket.try_acquire(start + d.retry_after_s).allowed)


class RetryAfterTests(unittest.TestCase):
    def test_denied_bucket_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_bucket_retry_after_equals_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0)
        self.assertAlmostEqual(d.retry_after_s, 0.25, places=12)

    def test_bucket_retry_after_admits_at_exact_time_for_many_rates(self) -> None:
        for rate in (0.3, 0.7, 1.1, 3.0, 9.99):
            for start in (0.0, 123.456, 1e9 + 0.37):
                bucket = TokenBucket(rate=rate, capacity=1.0, start_time=start)
                bucket.try_acquire(start)
                d = bucket.try_acquire(start)
                self.assertFalse(d.allowed, (rate, start))
                self.assertTrue(
                    bucket.try_acquire(start + d.retry_after_s).allowed, (rate, start)
                )

    def test_sliding_window_retry_after_waits_for_previous_window_to_drain(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(window, [0.0, 0.0])
        # At t=10 the two admissions sit in the previous window: estimate = 2 * (1 - f) + 0.
        # Admission needs 2 * (1 - f) + 1 <= 2, i.e. f >= 0.5, so the wait is 5 s.
        d = window.try_acquire(10.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 5.0, places=9)
        self.assertTrue(window.try_acquire(10.0 + d.retry_after_s).allowed)

    def test_sliding_window_retry_after_is_positive_and_admits(self) -> None:
        for limit, window_s, start in ((3, 1.0, 0.0), (5, 0.7, 1e9 + 0.1), (1, 2.5, 33.3)):
            counter = SlidingWindowCounter(limit=limit, window_s=window_s, start_time=start)
            for _ in range(limit):
                self.assertTrue(counter.try_acquire(start).allowed)
            d = counter.try_acquire(start)
            self.assertFalse(d.allowed)
            self.assertGreater(d.retry_after_s, 0.0)
            self.assertTrue(counter.try_acquire(start + d.retry_after_s).allowed, (limit, start))

    def test_sliding_window_full_current_window_waits_two_windows(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(window, [0.2, 0.3])
        d = window.try_acquire(0.4)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.6, places=9)
        self.assertTrue(window.try_acquire(0.4 + d.retry_after_s).allowed)


class SimulationStatsTests(unittest.TestCase):
    def test_report_counts_and_rejection_rate(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        report = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual((report.total, report.denied, report.rejection_rate), (0, 0, 0.0))

    def test_decisions_expose_remaining_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        report = simulate(bucket, [0.0, 0.0])
        self.assertAlmostEqual(report.decisions[0].remaining, 2.0)
        self.assertAlmostEqual(report.decisions[1].remaining, 1.0)

    def test_sliding_window_decisions_expose_remaining(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        report = simulate(window, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertAlmostEqual(report.decisions[2].remaining, 0.0)


class InvalidParameterTests(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0, math.nan):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_token_bucket_rejects_initial_tokens_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=-0.1)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for t in (math.nan, math.inf, "1.0", None, True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                bucket.try_acquire(t)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.try_acquire(math.nan)


class MonotonicTraceTests(unittest.TestCase):
    def test_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_window_rejects_decreasing_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.try_acquire(5.0)
        with self.assertRaises(ValueError):
            window.try_acquire(4.0)

    def test_simulate_rejects_unsorted_trace_without_touching_limiter(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.last_timestamp, 0.0)
        self.assertEqual(simulate(bucket, [0.0, 0.0]).allowed, 2)

    def test_simulate_rejects_trace_before_limiter_clock(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.try_acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(window, [9.0])

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
