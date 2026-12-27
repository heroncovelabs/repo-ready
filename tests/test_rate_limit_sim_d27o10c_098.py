import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_098 import (
    Decision,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
)

LARGE_TIMESTAMPS = (0.0, 1e9, 1.7e9 + 0.123, 123456.789)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_denied_burst_request_reports_zero_remaining(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_idle_period_refills_only_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        for _ in range(3):
            bucket.try_acquire(0.0)
        # Ten idle seconds would refill ten tokens, but capacity caps at three.
        self.assertEqual([bucket.try_acquire(10.0).allowed for _ in range(4)], [True, True, True, False])

    def test_cost_spends_several_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        self.assertTrue(bucket.try_acquire(0.0, cost=3).allowed)
        self.assertFalse(bucket.try_acquire(0.0, cost=3).allowed)
        self.assertTrue(bucket.try_acquire(0.0, cost=2).allowed)

    def test_initial_tokens_limit_first_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial_tokens=2)
        self.assertEqual([bucket.try_acquire(0.0).allowed for _ in range(3)], [True, True, False])


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_one_tenth_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial_tokens=0)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1  # ten accumulated 0.1 steps: 0.9999999999999999 in float
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_explicit_tenths_refill_exactly_one_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial_tokens=0)
        results = [bucket.try_acquire((i + 1) / 10).allowed for i in range(10)]
        self.assertEqual(results, [False] * 9 + [True])

    def test_fractional_rate_refill_is_exact_in_decimal(self) -> None:
        # 0.3 tokens/s over ten seconds is exactly three tokens.
        bucket = TokenBucket(rate=0.3, capacity=10, initial_tokens=0, start=0.0)
        self.assertEqual(bucket.try_acquire(10.0).remaining, 2.0)  # 3 tokens - 1 spent
        bucket = TokenBucket(rate=0.3, capacity=10, initial_tokens=0, start=0.0)
        decision = bucket.try_acquire(3.0)  # only 0.9 tokens so far
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1 / 3, places=9)  # 0.1 short / 0.3

    def test_start_time_sets_refill_origin(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial_tokens=0, start=100.0)
        self.assertFalse(bucket.try_acquire(100.5).allowed)
        self.assertTrue(bucket.try_acquire(101.0).allowed)

    def test_remaining_tokens_track_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4, initial_tokens=0)
        self.assertEqual(bucket.try_acquire(0.5).remaining, 0.0)  # 1 token - 1 spent
        result = bucket.try_acquire(1.0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.remaining, 0.0)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_exact_wait_for_missing_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4, initial_tokens=0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.5)
        bucket = TokenBucket(rate=2.0, capacity=4, initial_tokens=0)
        self.assertEqual(bucket.try_acquire(0.25).retry_after_s, 0.25)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        decision = bucket.try_acquire(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_denied_request_never_told_to_wait_zero(self) -> None:
        for rate in (0.3, 1.1, 7.0, 1e-3):
            for ts in LARGE_TIMESTAMPS:
                bucket = TokenBucket(rate=rate, capacity=1.1, initial_tokens=0, start=ts)
                decision = bucket.try_acquire(ts)
                self.assertFalse(decision.allowed)
                self.assertGreater(decision.retry_after_s, 0.0)

    def test_request_retried_after_exact_retry_after_is_admitted(self) -> None:
        for rate in (0.3, 1.1):
            for ts in LARGE_TIMESTAMPS:
                bucket = TokenBucket(rate=rate, capacity=1.1, initial_tokens=0, start=ts)
                denied = bucket.try_acquire(ts)
                retry_at = ts + denied.retry_after_s
                self.assertTrue(bucket.try_acquire(retry_at).allowed, (rate, ts))

    def test_retry_after_never_smaller_than_exact_wait(self) -> None:
        # Retry-after is rounded up: waiting exactly that long leaves no token
        # short by more than the rounding tolerance.
        bucket = TokenBucket(rate=0.3, capacity=1, initial_tokens=0, start=1e9)
        denied = bucket.try_acquire(1e9)
        self.assertGreaterEqual(denied.retry_after_s, 1 / 0.3)
        self.assertLess(denied.retry_after_s, 1 / 0.3 + 1e-6)


class TestSlidingWindowBurst(unittest.TestCase):
    def test_burst_up_to_limit_is_absorbed(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        decisions = [counter.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_previous_window_share_is_weighted(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            self.assertTrue(counter.try_acquire(0.0).allowed)
        # Halfway into the next window, half of the previous count (2) still
        # counts, so two more requests fit.
        self.assertTrue(counter.try_acquire(1.5).allowed)
        self.assertTrue(counter.try_acquire(1.5).allowed)
        self.assertFalse(counter.try_acquire(1.5).allowed)

    def test_two_idle_windows_reset_counter(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        self.assertEqual([counter.try_acquire(5.0).allowed for _ in range(3)], [True, True, False])

    def test_remaining_reports_headroom(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 3.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 2.0)


class TestSlidingWindowRetryAfter(unittest.TestCase):
    def test_retry_after_when_previous_window_full(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            counter.try_acquire(0.0)
        denied = counter.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        # Previous count 4 must decay to 3 - needs 0.25 of the window.
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)
        self.assertTrue(counter.try_acquire(1.25).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.5)
        denied = counter.try_acquire(0.6)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(0.6 + denied.retry_after_s).allowed)

    def test_denied_request_never_told_to_wait_zero(self) -> None:
        for window in (0.3, 1.1, 2.0):
            for ts in LARGE_TIMESTAMPS:
                counter = SlidingWindowCounter(limit=2, window_s=window)
                counter.try_acquire(ts)
                counter.try_acquire(ts)
                decision = counter.try_acquire(ts)
                self.assertFalse(decision.allowed)
                self.assertGreater(decision.retry_after_s, 0.0)

    def test_request_retried_after_exact_retry_after_is_admitted(self) -> None:
        for window in (0.3, 1.1):
            for ts in LARGE_TIMESTAMPS:
                counter = SlidingWindowCounter(limit=3, window_s=window)
                for _ in range(3):
                    counter.try_acquire(ts)
                denied = counter.try_acquire(ts + window / 7)
                self.assertFalse(denied.allowed, (window, ts))
                retry_at = ts + window / 7 + denied.retry_after_s
                self.assertTrue(counter.try_acquire(retry_at).allowed, (window, ts))


class TestSimulationStats(unittest.TestCase):
    def test_token_bucket_bursty_trace(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 4.0]
        result = bucket.simulate(trace)
        self.assertEqual(len(result.decisions), len(trace))
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))
        allowed = [d.allowed for d in result.decisions]
        self.assertEqual(allowed, [True, True, True, False, False, True, False, True])
        stats = result.stats
        self.assertIsInstance(stats, RejectionStats)
        self.assertEqual((stats.total, stats.allowed, stats.denied), (8, 5, 3))
        self.assertAlmostEqual(stats.rejection_rate, 3 / 8)
        self.assertEqual(stats.max_retry_after_s, max(d.retry_after_s for d in result.decisions))

    def test_sliding_window_trace_stats(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = counter.simulate([0.0, 0.1, 0.2, 0.9, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True])
        self.assertEqual(result.stats.denied, 2)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = TokenBucket(rate=1.0, capacity=1).simulate([])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_per_request_costs_are_applied(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4)
        result = bucket.simulate([0.0, 0.0], costs=[3, 2])
        self.assertEqual([d.allowed for d in result.decisions], [True, False])

    def test_costs_length_must_match_trace(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=4).simulate([0.0, 1.0], costs=[1])


class TestMonotonicInputs(unittest.TestCase):
    def test_token_bucket_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_sliding_window_rejects_backwards_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.9)

    def test_simulate_rejects_unsorted_trace(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2).simulate([0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).simulate([0.0, 2.0, 1.0])

    def test_equal_timestamps_are_allowed(self) -> None:
        result = TokenBucket(rate=1.0, capacity=2).simulate([1.0, 1.0, 1.0])
        self.assertEqual(result.stats.allowed, 2)

    def test_rejected_backwards_request_does_not_change_state(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2, initial_tokens=0)
        bucket.try_acquire(10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)
        self.assertTrue(bucket.try_acquire(11.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                bucket.try_acquire(bad)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=2, window_s=1.0).try_acquire(bad)

    def test_non_numeric_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2).try_acquire("1.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2).try_acquire(True)  # type: ignore[arg-type]


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_non_finite_parameters(self) -> None:
        for value in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate=value, capacity=1)
            with self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=value)

    def test_token_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate="1", capacity=1)  # type: ignore[arg-type]

    def test_initial_tokens_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=-1)

    def test_token_bucket_rejects_bad_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3)  # can never be admitted

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (1.5, True, "2"):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0, 0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=2, window_s=window)


if __name__ == "__main__":
    unittest.main()
