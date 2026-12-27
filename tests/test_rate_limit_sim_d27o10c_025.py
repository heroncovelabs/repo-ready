import math
import time
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d27o10c_025 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_full_capacity_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_token_bucket_starts_full_not_empty(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=3.0)
        self.assertTrue(bucket.acquire(10.0).allowed)
        self.assertEqual(bucket.acquire(10.0).remaining, 1.0)

    def test_sliding_window_absorbs_limit_burst(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [window.acquire(2.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_burst_refills_after_window_rotation(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.acquire(0.0).allowed)
        self.assertTrue(window.acquire(0.0).allowed)
        self.assertFalse(window.acquire(0.0).allowed)
        # Two windows later the previous counts no longer contribute.
        self.assertTrue(window.acquire(2.5).allowed)
        self.assertTrue(window.acquire(2.5).allowed)


class TestSlidingWindowEstimate(unittest.TestCase):
    def test_previous_window_weighted_by_overlap(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(8):
            window.acquire(0.0)  # previous window [0, 1) gets 8 admits
        # At t=1.25 overlap share of previous window is 0.75: estimate 6.
        d = window.acquire(1.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 10 - (8 * 0.75 + 1))

    def test_current_window_counts_fully(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        window.acquire(1.0)
        window.acquire(1.5)
        window.acquire(1.9)
        self.assertFalse(window.acquire(1.99).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        for _ in range(10):
            bucket.acquire(0.0)  # drain to zero
        last = None
        for i in range(1, 11):
            last = bucket.acquire(i * 0.1)
            if i < 10:
                self.assertFalse(last.allowed)
        self.assertTrue(last.allowed)
        self.assertEqual(last.remaining, 0.0)

    def test_refill_rate_point_three_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.acquire(0.0)
        self.assertTrue(bucket.acquire(10 / 3).allowed)

    def test_refill_rate_point_three_at_large_timestamp(self) -> None:
        t0 = 1_000_000_000.1
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.acquire(t0)
        self.assertTrue(bucket.acquire(t0 + 10 / 3).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_sliding_window_exact_boundary_rollover(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=0.1)
        self.assertTrue(window.acquire(0.0).allowed)
        self.assertFalse(window.acquire(0.05).allowed)
        # At 0.1 the previous admit still fully overlaps the sliding window.
        self.assertFalse(window.acquire(0.1).allowed)
        self.assertTrue(window.acquire(0.2).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1e6, capacity=1.0)
        bucket.acquire(0.0)
        d = bucket.acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.acquire(0.0).retry_after_s, 0.0)

    def test_token_bucket_retry_after_value(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.acquire(0.0)
        d = bucket.acquire(0.0)
        self.assertAlmostEqual(d.retry_after_s, 0.5)

    def test_token_bucket_retry_after_admitted_exactly(self) -> None:
        for rate in (0.3, 1.1, 3.7):
            for t0 in (0.0, 1234.5678, 1_000_000_000.1):
                with self.subTest(rate=rate, t0=t0):
                    bucket = TokenBucket(rate_per_s=rate, capacity=2.0)
                    bucket.acquire(t0)
                    bucket.acquire(t0)
                    d = bucket.acquire(t0)
                    self.assertFalse(d.allowed)
                    self.assertTrue(bucket.acquire(t0 + d.retry_after_s).allowed)

    def test_sliding_window_retry_after_admitted_exactly(self) -> None:
        for rate in (0.3, 1.1, 3.7):
            for t0 in (0.0, 1234.5678, 1_000_000_000.1):
                with self.subTest(rate=rate, t0=t0):
                    window = SlidingWindowCounter(limit=3, window_s=1.0 / rate)
                    for _ in range(3):
                        window.acquire(t0)
                    d = window.acquire(t0)
                    self.assertFalse(d.allowed)
                    self.assertGreater(d.retry_after_s, 0.0)
                    self.assertTrue(window.acquire(t0 + d.retry_after_s).allowed)

    def test_sliding_window_retry_after_is_not_premature(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        window.acquire(0.0)
        d = window.acquire(1.0)
        self.assertFalse(d.allowed)
        self.assertFalse(window.acquire(1.0 + d.retry_after_s / 2).allowed)
        self.assertTrue(window.acquire(1.0 + d.retry_after_s).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_rejects_non_finite_parameters(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_bool_and_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity="2")

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_rejects_invalid_timestamps(self) -> None:
        for bad in (math.nan, math.inf, -1.0, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=1.0).acquire(bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=1.0).acquire(bad)

    def test_rejects_non_monotonic_acquire(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.9)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.acquire(5.0)
        with self.assertRaises(ValueError):
            window.acquire(4.9)

    def test_simulate_rejects_non_monotonic_trace_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # Fail-closed: nothing was admitted before the trace was rejected.
        self.assertEqual(bucket.acquire(1.0).remaining, 4.0)

    def test_simulate_rejects_invalid_timestamp_in_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate(window, [0.0, math.nan])


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
        result = simulate(bucket, trace)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))
        self.assertEqual(result.decisions[2].time_s, 0.0)
        self.assertEqual(result.decisions[4].remaining, 0.0)
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertEqual(result.stats.max_retry_after_s,
                         max(d.retry_after_s for d in result.decisions))

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(window, [0.0, 0.1, 0.2, 1.6])
        # At 1.6 the previous window's 2 admits overlap 0.4: 0.8 + 1 <= 2.
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True])
        self.assertEqual(result.stats.rejected, 1)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 1.0, 1.0, 2.0]
        a = simulate(TokenBucket(0.7, 2.0), trace)
        b = simulate(TokenBucket(0.7, 2.0), trace)
        self.assertEqual(a, b)


class TestNoWallClock(unittest.TestCase):
    def test_limiters_never_read_wall_clock(self) -> None:
        with mock.patch.object(time, "time", side_effect=AssertionError), \
                mock.patch.object(time, "monotonic", side_effect=AssertionError), \
                mock.patch.object(time, "perf_counter", side_effect=AssertionError):
            simulate(TokenBucket(1.0, 2.0), [0.0, 0.1, 0.2])
            simulate(SlidingWindowCounter(2, 1.0), [0.0, 0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
