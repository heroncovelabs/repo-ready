import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_024 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
    validate_trace,
)


class TokenBucketBurstTests(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.request(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False, False])

    def test_remaining_tokens_reported_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        d1 = bucket.request(0.0)
        d2 = bucket.request(0.0)
        self.assertEqual((d1.remaining, d2.remaining), (2.0, 1.0))

    def test_burst_then_steady_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0]
        report = simulate(bucket, trace)
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, True, True, False, True, False, True],
        )
        self.assertEqual(report.stats.total, 8)
        self.assertEqual(report.stats.allowed, 6)
        self.assertEqual(report.stats.rejected, 2)
        self.assertAlmostEqual(report.stats.rejection_rate, 2 / 8)


class TokenBucketRefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t += 0.1
            last = bucket.request(t)
        # The tenth refill tick admits exactly one request.
        self.assertTrue(last.allowed)

    def test_refill_at_rate_0_3_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        d = bucket.request(0.0)
        self.assertFalse(d.allowed)
        self.assertTrue(bucket.request(d.retry_after_s).allowed)

    def test_refill_at_rate_1_1_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        d = bucket.request(0.0)
        self.assertFalse(d.allowed)
        self.assertTrue(bucket.request(d.retry_after_s).allowed)

    def test_large_timestamp_retry_is_admitted(self) -> None:
        base = 1_700_000_000.1
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.request(base)
        d = bucket.request(base)
        self.assertFalse(d.allowed)
        self.assertTrue(bucket.request(base + d.retry_after_s).allowed)

    def test_tokens_never_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        d = bucket.request(1000.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 1.0)


class SlidingWindowCounterTests(unittest.TestCase):
    def test_fresh_window_admits_limit_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        allowed = [counter.request(0.0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(counter.request(5.0).allowed)
        # At t=15 the previous window (10 admitted) overlaps 50%: estimate 5.
        d = counter.request(15.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 4.0)

    def test_denied_request_gets_positive_retry_after(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(0.0)
        d = counter.request(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(counter.request(d.retry_after_s).allowed)

    def test_retry_after_at_fractional_rate_is_admitted(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=0.7)
        for _ in range(3):
            counter.request(0.0)
        d = counter.request(0.1)
        self.assertFalse(d.allowed)
        self.assertTrue(counter.request(0.1 + d.retry_after_s).allowed)

    def test_retry_after_when_next_window_needed(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(1.0)
        counter.request(2.0)
        d = counter.request(3.0)
        self.assertFalse(d.allowed)
        self.assertTrue(counter.request(3.0 + d.retry_after_s).allowed)

    def test_simulate_sliding_window_stats(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        report = simulate(counter, [0.0, 0.1, 0.2, 1.5])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertEqual(report.stats.rejected, 1)


class RetryAfterTests(unittest.TestCase):
    def test_denied_retry_after_is_never_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.request(0.0)
        d = bucket.request(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertAlmostEqual(d.retry_after_s, 1 / 3, places=9)

    def test_allowed_retry_after_is_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)

    def test_retry_after_is_float_and_finite(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.request(0.0)
        d = bucket.request(0.0)
        self.assertIsInstance(d.retry_after_s, float)
        self.assertTrue(math.isfinite(d.retry_after_s))
        self.assertIsInstance(d, Decision)


class InvalidParameterTests(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_sliding_window_rejects_non_positive_limit_and_window(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=-1, window_s=1.0)

    def test_non_finite_parameters_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_bool_parameter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)

    def test_non_positive_cost_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(5.0)
        with self.assertRaises(ValueError):
            counter.request(4.9)

    def test_non_monotonic_trace_rejected_before_replay(self) -> None:
        with self.assertRaises(ValueError):
            validate_trace([0.0, 2.0, 1.0])
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])

    def test_non_finite_trace_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_trace([0.0, math.nan])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.inf])

    def test_equal_timestamps_are_monotonic(self) -> None:
        self.assertEqual(validate_trace([1.0, 1.0, 2.0]), [1.0, 1.0, 2.0])

    def test_empty_trace_has_zero_stats(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(report.stats.total, 0)
        self.assertEqual(report.stats.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
