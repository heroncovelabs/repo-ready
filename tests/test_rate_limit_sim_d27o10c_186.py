import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_186 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
    validate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_full_bucket_absorbs_burst_then_denies(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.allow(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)
        self.assertGreater(decisions[5].retry_after_s, 0.0)

    def test_token_bucket_burst_is_bounded_by_capacity_not_elapsed_time(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 100.0, 100.0, 100.0])
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)

    def test_sliding_window_admits_up_to_limit_in_burst(self):
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        decisions = [counter.allow(0.1) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(counter.count_current, 3)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, initial_tokens=0.0)
        for k in range(1, 10):
            self.assertFalse(bucket.allow(k * 0.1).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_ten_steps_of_0_1_at_rate_1_give_one_token(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=0.0)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.allow(t).allowed)
        t += 0.1
        decision = bucket.allow(t)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=0.0)
        self.assertTrue(bucket.allow(1000.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 1.0, places=9)

    def test_fractional_rates_refill_exactly_at_retry_boundary(self):
        for rate in (0.3, 1.1):
            for base in (0.0, 1e9, 1e12):
                with self.subTest(rate=rate, base=base):
                    bucket = TokenBucket(rate, capacity=1, initial_tokens=0.0,
                                         start_time=base)
                    denied = bucket.allow(base)
                    self.assertFalse(denied.allowed)
                    retry_time = base + denied.retry_after_s
                    self.assertTrue(bucket.allow(retry_time).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=1, initial_tokens=0.999999999999)
        d = bucket.allow(0.0)
        self.assertTrue(d.allowed)
        d = bucket.allow(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_retry_after_equals_deficit_over_rate(self):
        bucket = TokenBucket(rate_per_s=0.5, capacity=3, initial_tokens=0.0)
        d = bucket.allow(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 2.0, places=9)

    def test_allowed_decision_has_zero_retry_after(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_admits_at_exact_time_previous_window(self):
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.allow(0.5).allowed)
        d = counter.allow(1.0)  # previous=10 with full overlap: est 10
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(counter.allow(1.0 + d.retry_after_s).allowed)

    def test_sliding_window_retry_admits_when_current_window_full(self):
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for _ in range(3):
            counter.allow(0.2)
        d = counter.allow(0.9)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(counter.allow(0.9 + d.retry_after_s).allowed)

    def test_sliding_window_fractional_limit_retry_exact_at_large_timestamp(self):
        base = 1e9
        counter = SlidingWindowCounter(limit=4, window_s=0.3)
        for _ in range(4):
            counter.allow(base)
        d = counter.allow(base)
        self.assertFalse(d.allowed)
        self.assertTrue(counter.allow(base + d.retry_after_s).allowed)


class TestSlidingEstimate(unittest.TestCase):
    def test_previous_window_contribution_decays_linearly(self):
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.allow(0.5)
        # Window 1 starts at t=1.0: previous count 10 fully overlaps.
        self.assertFalse(counter.allow(1.0).allowed)
        # At t=1.5 the previous window overlaps by half: 10*0.5 = 5 admitted.
        admitted = sum(counter.allow(1.5).allowed for _ in range(10))
        self.assertEqual(admitted, 5)

    def test_previous_window_dropped_after_two_windows(self):
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.allow(0.0)
        counter.allow(0.0)
        self.assertTrue(counter.allow(2.5).allowed)
        self.assertTrue(counter.allow(2.5).allowed)


class TestSimulate(unittest.TestCase):
    def test_per_request_decisions_and_stats(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 4.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertEqual(result.decisions[2].timestamp, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self):
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_rate_rejected(self):
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, 1)

    def test_non_positive_capacity_rejected(self):
        for cap in (0, -2, math.nan, math.inf):
            with self.subTest(capacity=cap):
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, cap)

    def test_capacity_below_one_token_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 0.5)

    def test_initial_tokens_outside_range_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2, initial_tokens=-0.1)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2, initial_tokens=2.5)

    def test_non_positive_window_or_limit_rejected(self):
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=-1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=math.inf, window_s=1.0)

    def test_non_finite_start_time_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1, start_time=math.nan)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(1, 1.0, start_time=math.inf)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_trace_rejected_by_simulate(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 5), [0.0, 2.0, 1.0])

    def test_limiter_rejects_time_going_backwards_between_calls(self):
        bucket = TokenBucket(1.0, 5)
        bucket.allow(3.0)
        with self.assertRaises(ValueError):
            bucket.allow(2.0)
        counter = SlidingWindowCounter(1, 1.0)
        counter.allow(3.0)
        with self.assertRaises(ValueError):
            counter.allow(2.0)

    def test_non_finite_or_non_numeric_timestamps_rejected(self):
        for bad in (math.nan, math.inf, -math.inf, None, "1.0", True):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    validate_trace([0.0, bad])
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, 1).allow(bad)

    def test_equal_timestamps_are_monotonic(self):
        self.assertEqual(validate_trace([1.0, 1.0, 2.0]), (1.0, 1.0, 2.0))


if __name__ == "__main__":
    unittest.main()
