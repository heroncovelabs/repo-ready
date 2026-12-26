import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_full_burst_then_denies(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate=1.0)
        decisions = [bucket.acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_token_bucket_burst_does_not_exceed_capacity_after_idle(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1.0)
        for _ in range(3):
            bucket.acquire(0.0)
        # A long idle period refills only up to capacity, not beyond it.
        decisions = [bucket.acquire(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_sliding_window_absorbs_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_sliding_window_previous_window_weighs_into_burst(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            window.acquire(0.0)
        # At the start of the next window the whole previous window still counts.
        self.assertFalse(window.acquire(10.0).allowed)
        # Halfway through, only half of it still overlaps the trailing window.
        self.assertTrue(window.acquire(15.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1.0, start_ts=0.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denials = [bucket.acquire(0.1 * i) for i in range(1, 10)]
        self.assertTrue(all(not d.allowed for d in denials))
        self.assertTrue(bucket.acquire(1.0).allowed)

    def test_rate_0_3_admits_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=0.3)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(0.0 + denied.retry_after_s).allowed)

    def test_rate_1_1_admits_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1.1)
        self.assertTrue(bucket.acquire(2.0).allowed)
        denied = bucket.acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(2.0 + denied.retry_after_s).allowed)

    def test_large_timestamps_admit_exactly_at_retry_after(self) -> None:
        start = 1.7e9 + 0.1
        bucket = TokenBucket(capacity=1, refill_rate=0.3, start_ts=start)
        self.assertTrue(bucket.acquire(start).allowed)
        denied = bucket.acquire(start)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(start + denied.retry_after_s).allowed)

    def test_sliding_window_large_timestamps_admit_exactly_at_retry_after(self) -> None:
        start = 1.7e9 + 0.7
        window = SlidingWindowCounter(limit=2, window_s=0.3, start_ts=start)
        self.assertTrue(window.acquire(start).allowed)
        self.assertTrue(window.acquire(start).allowed)
        denied = window.acquire(start)
        self.assertFalse(denied.allowed)
        self.assertTrue(window.acquire(start + denied.retry_after_s).allowed)

    def test_just_before_retry_after_is_still_denied(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=2.0)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.4).allowed)
        self.assertTrue(bucket.acquire(0.5).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_token_bucket_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=2.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)
        self.assertGreaterEqual(denied.retry_after_s, 0.25)

    def test_retry_after_is_rounded_up_never_short_of_exact_wait(self) -> None:
        from fractions import Fraction

        bucket = TokenBucket(capacity=1, refill_rate=0.3)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.0)
        # Exact wait is 1 / 0.3 = 10/3 seconds; the float must not undershoot it.
        self.assertGreaterEqual(Fraction(denied.retry_after_s), Fraction(10, 3))
        self.assertLess(denied.retry_after_s - 10 / 3, 1e-12)

    def test_denied_retry_after_is_never_zero(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1e9)
        bucket.acquire(0.0)
        denied = bucket.acquire(1e-12)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_allowed_request_reports_zero_retry_after(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1.0)
        self.assertEqual(bucket.acquire(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_after_when_current_window_full(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.acquire(0.0)
        window.acquire(0.0)
        denied = window.acquire(0.0)
        self.assertFalse(denied.allowed)
        # Current count fills the limit, so the wait runs to the next window
        # start plus half of it, when the previous count has decayed to 1.
        self.assertAlmostEqual(denied.retry_after_s, 15.0, places=9)
        self.assertFalse(window.acquire(14.9).allowed)
        self.assertTrue(window.acquire(15.0).allowed)

    def test_sliding_window_retry_after_from_decaying_previous_window(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            window.acquire(0.0)
        denied = window.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5, places=9)
        self.assertFalse(window.acquire(12.4).allowed)
        self.assertTrue(window.acquire(12.5).allowed)

    def test_sliding_window_denied_retry_after_is_never_zero(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1e9)
        window.acquire(0.0)
        denied = window.acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity=1, refill_rate=rate)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity=1, refill_rate=rate)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        for capacity in (0, -2, 0.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(capacity=capacity, refill_rate=1.0)

    def test_token_bucket_rejects_non_finite_capacity(self) -> None:
        for capacity in (math.nan, math.inf):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(capacity=capacity, refill_rate=1.0)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_or_non_finite_window(self) -> None:
        for window in (0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_numeric_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(capacity="5", refill_rate=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=True, refill_rate=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, refill_rate=None)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1.0)
        for ts in (math.nan, math.inf, -math.inf):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.acquire(ts)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.acquire(math.nan)


class TestMonotonicTraces(unittest.TestCase):
    def test_token_bucket_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate=1.0)
        bucket.acquire(10.0)
        with self.assertRaises(ValueError):
            bucket.acquire(9.5)

    def test_sliding_window_rejects_time_going_backwards(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        window.acquire(10.0)
        with self.assertRaises(ValueError):
            window.acquire(9.5)

    def test_request_before_start_rejected(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=1.0, start_ts=5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)

    def test_non_monotonic_trace_rejected_before_any_state_change(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, 0.0, 5.0, 4.0])
        # Nothing from the malformed trace was applied: the bucket is still full.
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(0.0).allowed)


class TestSimulation(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        trace = [0.0] * 4 + [0.5, 0.5] + [10.0] * 3
        result = simulate(TokenBucket(capacity=3, refill_rate=1.0), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, False, True, True, True],
        )
        self.assertEqual(result.stats.total, 9)
        self.assertEqual(result.stats.allowed, 6)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 3 / 9)

    def test_decisions_report_remaining_tokens(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate=1.0), [0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [1.0, 0.0, 0.0])
        self.assertEqual(result.decisions[2].retry_after_s, 1.0)

    def test_sliding_window_trace_stats(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=10.0), [0.0, 1.0, 2.0, 12.0])
        # At t=12 the previous window still contributes 2 * 0.8 = 1.6, so denied.
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False])
        self.assertEqual(result.stats.denied, 2)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate=1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())


if __name__ == "__main__":
    unittest.main()
