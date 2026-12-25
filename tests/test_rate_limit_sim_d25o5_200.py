import math
import unittest

from repo_ready.rate_limit_sim_d25o5_200 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    burst_trace,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_full_capacity_burst_then_denies(self):
        bucket = TokenBucket(capacity=5, rate_per_s=1.0)
        result = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)

    def test_bucket_refills_after_burst(self):
        bucket = TokenBucket(capacity=3, rate_per_s=1.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, True, False])

    def test_sliding_window_admits_limit_then_denies_in_burst(self):
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        result = simulate(window, [0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])

    def test_burst_trace_feeds_simulation(self):
        trace = burst_trace([(0.0, 3, 0.0), (5.0, 3, 0.5)])
        self.assertEqual(trace, (0.0, 0.0, 0.0, 5.0, 5.5, 6.0))
        # rate 0.1/s: after the first burst empties the bucket, only 0.5 tokens
        # have refilled by t=5.0, so the second burst is denied.
        result = simulate(TokenBucket(capacity=3, rate_per_s=0.1), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 3)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self):
        bucket = TokenBucket(capacity=10, rate_per_s=1.0, start_s=0.0)
        for _ in range(10):
            self.assertTrue(bucket.try_acquire(0.0).allowed)  # drain
        t = 0.0
        for _ in range(10):
            t += 0.1  # ten refills of 0.1 s at 1 token/s
        self.assertTrue(bucket.try_acquire(t).allowed)
        self.assertFalse(bucket.try_acquire(t).allowed)

    def test_refill_over_ten_steps_of_point_one_yields_exactly_one_token(self):
        bucket = TokenBucket(capacity=1, rate_per_s=1.0, start_s=0.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        for i in range(1, 11):
            d = bucket.try_acquire(i * 0.1)
            if i < 10:
                self.assertFalse(d.allowed)
        self.assertTrue(d.allowed)

    def test_retry_after_is_admitted_at_rate_0_3(self):
        self._assert_retry_admitted(rate=0.3)

    def test_retry_after_is_admitted_at_rate_1_1(self):
        self._assert_retry_admitted(rate=1.1)

    def test_retry_after_is_admitted_at_large_timestamps(self):
        self._assert_retry_admitted(rate=0.3, base=1e9 + 0.123)
        self._assert_retry_admitted(rate=1.1, base=1e12 + 0.7)

    def _assert_retry_admitted(self, rate, base=0.0):
        bucket = TokenBucket(capacity=1, rate_per_s=rate, start_s=base)
        self.assertTrue(bucket.try_acquire(base).allowed)
        denied = bucket.try_acquire(base)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.try_acquire(base + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admitted_at_large_timestamps(self):
        for base in (0.0, 1e9 + 0.25, 1e12 + 0.7):
            window = SlidingWindowCounter(limit=3, window_s=1.1)
            for _ in range(3):
                self.assertTrue(window.try_acquire(base).allowed)
            denied = window.try_acquire(base + 0.01)
            self.assertFalse(denied.allowed)
            self.assertTrue(window.try_acquire(base + 0.01 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self):
        bucket = TokenBucket(capacity=1, rate_per_s=1000.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_allowed_request_has_zero_retry_after(self):
        d = TokenBucket(capacity=2, rate_per_s=1.0).try_acquire(0.0)
        self.assertEqual(d.retry_after_s, 0.0)
        self.assertTrue(d.allowed)

    def test_bucket_retry_matches_deficit_over_rate(self):
        bucket = TokenBucket(capacity=2, rate_per_s=0.5)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0)
        self.assertAlmostEqual(d.retry_after_s, 2.0, places=6)

    def test_sliding_window_retry_points_at_previous_window_decay(self):
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(0.0)
        d = window.try_acquire(5.0)
        self.assertFalse(d.allowed)
        # window [0,10) holds 2 (=limit); at t=10 prev=2 and est=2*(1-f) must be <= 1,
        # so f=0.5 -> t=15, i.e. retry_after = 10 from t=5.
        self.assertAlmostEqual(d.retry_after_s, 10.0, places=6)
        self.assertTrue(window.try_acquire(5.0 + d.retry_after_s).allowed)

    def test_remaining_reports_capacity_left(self):
        bucket = TokenBucket(capacity=3, rate_per_s=1.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 2.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 1.0)

    def test_stats_aggregate_rejections(self):
        result = simulate(TokenBucket(capacity=2, rate_per_s=1.0), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)
        self.assertIsInstance(result.decisions[0], Decision)


class TestValidation(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self):
        for rate in (0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                TokenBucket(capacity=1, rate_per_s=rate)

    def test_bucket_rejects_non_positive_capacity(self):
        for cap in (0, -2.0, float("nan")):
            with self.assertRaises(ValueError):
                TokenBucket(capacity=cap, rate_per_s=1.0)

    def test_bucket_rejects_bool_parameters(self):
        with self.assertRaises(ValueError):
            TokenBucket(capacity=True, rate_per_s=1.0)

    def test_window_rejects_invalid_limit_and_window(self):
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1.5, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=-3.0)

    def test_non_monotonic_trace_fails_closed(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(capacity=5, rate_per_s=1.0), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=5, window_s=1.0), [1.0, 0.5])

    def test_non_finite_timestamp_rejected(self):
        for bad in (float("nan"), float("inf"), -math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(capacity=1, rate_per_s=1.0).try_acquire(bad)

    def test_timestamp_before_start_rejected(self):
        bucket = TokenBucket(capacity=1, rate_per_s=1.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_burst_trace_rejects_non_monotonic_bursts(self):
        with self.assertRaises(ValueError):
            burst_trace([(5.0, 2, 0.0), (1.0, 1, 0.0)])
        with self.assertRaises(ValueError):
            burst_trace([(0.0, -1, 0.0)])
        with self.assertRaises(ValueError):
            burst_trace([(0.0, 2, -0.5)])


if __name__ == "__main__":
    unittest.main()
