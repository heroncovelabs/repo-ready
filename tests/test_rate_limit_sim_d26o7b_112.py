import math
import time
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d26o7b_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=5, timestamps=[0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False])
        self.assertEqual(result.decisions[4].remaining, 0.0)

    def test_burst_refills_only_at_rate(self) -> None:
        result = simulate_token_bucket(rate=2.0, capacity=3, timestamps=[0.0, 0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, True, True])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        result = simulate_sliding_window(limit=4, window_s=1.0, timestamps=[0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])

    def test_sliding_window_weights_previous_window(self) -> None:
        # 10 admitted in window 0; at t=1.5 the previous window contributes 10 * 0.5 = 5,
        # so exactly five more fit before the estimate reaches the limit of 10.
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(limiter.request(0.0).allowed)
        allowed = [limiter.request(1.5).allowed for _ in range(6)]
        self.assertEqual(allowed, [True] * 5 + [False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_one_tenth_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        # Ten refills of 0.1 tokens each (0.01 s at rate 10) must sum to one token.
        for k in range(1, 11):
            decision = bucket.request(k / 100)
        self.assertTrue(decision.allowed)

    def test_ten_tenth_refills_are_not_short_by_float_rounding(self) -> None:
        # Each refill is 0.1 token; the exact sum over ten steps is one token, but
        # the float timestamps make the naive product land a few ulps below 1.
        cases = [(0.7, 0.0), (1.1, 1.0e6 + 0.1), (3.3, 0.0), (7.0, 1.0e9 + 0.1)]
        for rate, start in cases:
            with self.subTest(rate=rate, start=start):
                step = 1 / rate / 10
                bucket = TokenBucket(rate=rate, capacity=1.0, start=start)
                self.assertTrue(bucket.request(start).allowed)
                for k in range(1, 10):
                    self.assertFalse(bucket.request(start + k * step).allowed)
                self.assertTrue(bucket.request(start + 10 * step).allowed)

    def test_retry_admitted_exactly_at_retry_after_rate_0_3(self) -> None:
        self._assert_retry_admitted(rate=0.3, start=0.0)

    def test_retry_admitted_exactly_at_retry_after_rate_1_1(self) -> None:
        self._assert_retry_admitted(rate=1.1, start=0.0)

    def test_retry_admitted_exactly_at_retry_after_large_timestamp(self) -> None:
        for rate in (0.3, 1.1, 7.0):
            self._assert_retry_admitted(rate=rate, start=1.0e9 + 0.1)

    def test_sliding_retry_admitted_exactly_at_large_timestamp(self) -> None:
        for start in (0.0, 1.0e9 + 0.3, 3.0e6 + 0.7):
            limiter = SlidingWindowCounter(limit=3, window_s=0.7, start=start)
            for _ in range(3):
                self.assertTrue(limiter.request(start).allowed)
            denied = limiter.request(start + 0.1)
            self.assertFalse(denied.allowed)
            self.assertTrue(limiter.request(start + 0.1 + denied.retry_after_s).allowed)

    def _assert_retry_admitted(self, rate: float, start: float) -> None:
        bucket = TokenBucket(rate=rate, capacity=2.0, start=start)
        bucket.request(start)
        bucket.request(start)
        denied = bucket.request(start)
        self.assertFalse(denied.allowed)
        retry = bucket.request(start + denied.retry_after_s)
        self.assertTrue(retry.allowed, f"rate={rate} start={start}")


class TestRetryAfter(unittest.TestCase):
    def test_admitted_requests_report_zero_retry(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=2, timestamps=[0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0.0, 0.0])

    def test_denied_request_is_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate=1.0e6, capacity=1.0)
        bucket.request(5.0)
        denied = bucket.request(5.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_value(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15, places=12)

    def test_sliding_window_retry_points_to_next_window(self) -> None:
        # Denied at 0.5 with 4 in the current window: earliest admission is when the
        # previous window's 4 requests decay to 3, i.e. t = 1.25.
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            limiter.request(0.0)
        denied = limiter.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75, places=12)
        self.assertFalse(limiter.request(1.0).allowed)
        self.assertTrue(limiter.request(1.25).allowed)

    def test_sliding_window_limit_one_waits_two_windows_when_needed(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        denied = limiter.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.request(0.5 + denied.retry_after_s).allowed)

    def test_remaining_reports_available_tokens(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=3, timestamps=[0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])


class TestTraceStats(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=2, timestamps=[0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.rejected, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_rate_rejected(self) -> None:
        for rate in (0, 0.0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_non_positive_or_non_finite_capacity_rejected(self) -> None:
        for capacity in (0, -2, 0.5, math.nan, math.inf, False):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_non_positive_window_rejected(self) -> None:
        for window in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_limit_must_be_positive_integer(self) -> None:
        for limit in (0, -3, 1.5, math.inf, math.nan, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start=math.nan)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1.0, start=math.inf)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_rejected_by_token_bucket(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(rate=1.0, capacity=5, timestamps=[1.0, 0.5])

    def test_decreasing_timestamp_rejected_by_sliding_window(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window(limit=5, window_s=1.0, timestamps=[2.0, 1.0])

    def test_timestamp_before_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start=10.0).request(9.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, None, "1.0"):
            with self.subTest(ts=bad), self.assertRaises(ValueError):
                simulate_token_bucket(rate=1.0, capacity=5, timestamps=[bad])

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=2, timestamps=[1.0, 1.0])
        self.assertEqual(result.stats.allowed, 2)


class TestDeterminism(unittest.TestCase):
    def test_no_wall_clock_is_read(self) -> None:
        with mock.patch.object(time, "time", side_effect=AssertionError), \
             mock.patch.object(time, "monotonic", side_effect=AssertionError):
            result = simulate_sliding_window(limit=2, window_s=1.0, timestamps=[0.0, 0.1, 0.2])
        self.assertEqual(result.stats.allowed, 2)

    def test_replay_is_identical(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.2, 0.9, 1.7]
        self.assertEqual(
            simulate_token_bucket(0.5, 2, trace),
            simulate_token_bucket(0.5, 2, trace),
        )


if __name__ == "__main__":
    unittest.main()
