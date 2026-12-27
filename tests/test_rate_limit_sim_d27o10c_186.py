import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_186 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_token_bucket_burst_is_bounded_by_capacity_not_elapsed_time(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        for _ in range(3):
            bucket.try_acquire(0.0)
        # A long idle period refills only up to capacity, not beyond it.
        decisions = [bucket.try_acquire(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.try_acquire(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_sliding_window_previous_window_weighs_into_burst(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(5.0).allowed)
        # Start of next window: previous count 10 still fully overlaps.
        self.assertFalse(counter.try_acquire(10.0).allowed)
        # Halfway through the next window, previous contributes 5 -> 5 + 1 <= 10.
        decisions = [counter.try_acquire(15.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5)
        self.assertFalse(counter.try_acquire(15.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        for i in range(1, 11):
            # Timestamps are i * 0.1 each, so they stay exact in float.
            t = round(i * 0.1, 10)
            decision = bucket.try_acquire(t)
            if i == 10:
                self.assertTrue(decision.allowed)
            else:
                self.assertFalse(decision.allowed)

    def test_rate_point_three_refill_admits_at_exact_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(1.0 + denied.retry_after_s).allowed)

    def test_rate_point_one_ten_refills_give_exactly_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 10 seconds at 0.1 tokens/s is exactly one token.
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_large_timestamps_keep_refill_precision(self) -> None:
        base = 1.0e9
        bucket = TokenBucket(rate_per_s=1.1, capacity=2.0, start_s=base)
        self.assertTrue(bucket.try_acquire(base).allowed)
        self.assertTrue(bucket.try_acquire(base).allowed)
        denied = bucket.try_acquire(base)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(base + denied.retry_after_s).allowed)

    def test_sliding_window_large_timestamps_admit_at_exact_retry(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=0.3, start_s=1.0e9)
        for _ in range(3):
            self.assertTrue(counter.try_acquire(1.0e9 + 0.1).allowed)
        denied = counter.try_acquire(1.0e9 + 0.2)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(1.0e9 + 0.2 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_token_bucket_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)

    def test_allowed_request_reports_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_token_bucket_retry_admits_at_exact_time_for_awkward_rates(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.3, 1.0 / 3.0):
            for start in (0.0, 12345.678, 1.0e9 + 0.25):
                with self.subTest(rate=rate, start=start):
                    bucket = TokenBucket(rate_per_s=rate, capacity=1.0, start_s=start)
                    bucket.try_acquire(start)
                    denied = bucket.try_acquire(start)
                    self.assertFalse(denied.allowed)
                    self.assertTrue(bucket.try_acquire(start + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admits_at_exact_time(self) -> None:
        for limit, window in ((1, 1.0), (3, 0.7), (5, 2.5), (10, 1.1)):
            with self.subTest(limit=limit, window=window):
                counter = SlidingWindowCounter(limit=limit, window_s=window)
                for _ in range(limit):
                    self.assertTrue(counter.try_acquire(0.0).allowed)
                denied = counter.try_acquire(0.0)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(counter.try_acquire(denied.retry_after_s).allowed)

    def test_sliding_window_retry_into_next_window_when_previous_exhausted(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        denied = counter.try_acquire(1.0)
        # Previous window fully counted (weight 1 at the boundary) -> must wait
        # until the previous count has decayed enough for one more admission.
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(1.0 + denied.retry_after_s).allowed)

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 2.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 1.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 0.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 0.0)


class TestSimulation(unittest.TestCase):
    def test_per_request_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        report = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True, False])
        self.assertEqual(report.stats.total, 5)
        self.assertEqual(report.stats.allowed, 3)
        self.assertEqual(report.stats.denied, 2)
        self.assertAlmostEqual(report.stats.rejection_rate, 0.4)
        self.assertEqual(report.decisions[0].timestamp_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(report.stats.total, 0)
        self.assertEqual(report.stats.rejection_rate, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.15, 0.4, 0.4, 2.0]
        first = simulate(SlidingWindowCounter(limit=2, window_s=0.5), trace)
        second = simulate(SlidingWindowCounter(limit=2, window_s=0.5), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_token_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (2.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_or_non_finite_window(self) -> None:
        for window in (0.0, -1.0, math.inf, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=math.nan)


class TestMonotonicTraces(unittest.TestCase):
    def test_simulate_rejects_decreasing_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [1.0, 0.5])

    def test_simulate_rejects_trace_before_start(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=5.0), [4.0])

    def test_limiter_rejects_backwards_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(1.0)

    def test_limiter_rejects_non_finite_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for ts in (math.nan, math.inf, -math.inf):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.try_acquire(ts)

    def test_simulate_rejects_non_finite_trace_entry(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [0.0, math.nan])

    def test_equal_timestamps_are_allowed(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), [1.0, 1.0])
        self.assertEqual(report.stats.allowed, 2)


if __name__ == "__main__":
    unittest.main()
