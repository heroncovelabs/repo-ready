import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_086 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, start_time=0.0)
        result = simulate(bucket, [0.0] * 7)
        allowed = [d.allowed for d in result.decisions]
        self.assertEqual(allowed, [True] * 5 + [False] * 2)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 2)

    def test_bucket_refills_after_burst(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0, start_time=0.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 0.5, 0.5])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, True, False])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0, start_time=0.0)
        result = simulate(counter, [0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])

    def test_remaining_reports_tokens_after_each_decision(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0, start_time=0.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start_time=0.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        step = 0.1
        for i in range(1, 11):
            decision = bucket.try_acquire(i * step)
        self.assertTrue(decision.allowed)

    def test_ten_small_refills_of_point_one_at_rate_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0, start_time=0.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        # Ten refills of 0.1 s at rate 1.0 must produce exactly one token.
        results = [bucket.try_acquire(0.1 * i) for i in range(1, 11)]
        self.assertTrue(results[-1].allowed)
        self.assertEqual(sum(d.allowed for d in results), 1)

    def test_retry_at_exact_retry_after_is_admitted_rate_point_three(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0, start_time=0.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(1.0 + denied.retry_after_s).allowed)

    def test_retry_at_exact_retry_after_is_admitted_rate_point_one_one(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=2.0, start_time=0.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(0.2 + denied.retry_after_s).allowed)

    def test_retry_at_exact_retry_after_at_large_timestamp(self) -> None:
        base = 1.7e9 + 0.123
        bucket = TokenBucket(rate=0.3, capacity=1.0, start_time=base)
        self.assertTrue(bucket.try_acquire(base).allowed)
        denied = bucket.try_acquire(base + 0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(base + 0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_at_exact_retry_after_is_admitted(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0, start_time=0.0)
        for _ in range(3):
            counter.try_acquire(0.0)
        # Previous window holds 3; at t=1.1 the estimate 2.7 + 1 exceeds 3.
        denied = counter.try_acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(1.1 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_at_large_timestamp_and_odd_rate(self) -> None:
        base = 1.7e9
        counter = SlidingWindowCounter(limit=2, window_s=0.3, start_time=base)
        counter.try_acquire(base)
        counter.try_acquire(base)
        denied = counter.try_acquire(base + 0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(base + 0.1 + denied.retry_after_s).allowed)

    def test_sliding_window_previous_share_decays_linearly(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0, start_time=0.0)
        for _ in range(4):
            counter.try_acquire(0.0)
        # Previous window holds 4: estimate at f=0.4 is 2.4, so 2.4 + 1 fits.
        self.assertTrue(counter.try_acquire(1.0 + 0.4).allowed)
        # Current now holds 1. At f=0.5: 4 * 0.5 + 1 + 1 = 4 fits, one more does not.
        self.assertTrue(counter.try_acquire(1.0 + 0.5).allowed)
        self.assertFalse(counter.try_acquire(1.0 + 0.5).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start_time=0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_after_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=2.0, start_time=0.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        # Deficit is 0.5 tokens at 0.5 tokens/s.
        self.assertAlmostEqual(denied.retry_after_s, 1.0, places=9)

    def test_sliding_window_retry_after_follows_window_fraction(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0, start_time=0.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        denied = counter.try_acquire(5.0)
        self.assertFalse(denied.allowed)
        # Window rolls at 10.0 with previous=2; estimate 2*(1-f) + 1 <= 2 needs f >= 0.5, i.e. t=15.
        self.assertAlmostEqual(denied.retry_after_s, 10.0, places=9)

    def test_sliding_window_retry_after_when_current_window_full(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0, start_time=0.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        denied = counter.try_acquire(12.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(12.0 + denied.retry_after_s).allowed)


class TestSimulationStats(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0, start_time=0.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, [])


class TestDeterminism(unittest.TestCase):
    def test_same_trace_gives_same_decisions(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.35, 0.9, 1.2, 1.2, 2.0]
        first = simulate(TokenBucket(rate=1.3, capacity=2.0), trace)
        second = simulate(TokenBucket(rate=1.3, capacity=2.0), trace)
        self.assertEqual(first.decisions, second.decisions)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_numeric_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate="1.0", capacity=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)  # type: ignore[arg-type]


class TestInvalidTraces(unittest.TestCase):
    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 2.0, 1.0])

    def test_non_monotonic_trace_rejected_for_sliding_window(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [1.0, 0.5])

    def test_out_of_order_direct_call_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start_time=0.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_timestamp_before_start_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start_time=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, bad])

    def test_non_numeric_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, "1.0"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
