import unittest

from repo_ready.rate_limit_sim_d27o9b_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_denied_burst_request_reports_remaining_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_bucket_starts_full(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        first = bucket.try_acquire(10.0)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 2.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertEqual(decision.remaining, 1.0)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.try_acquire(5.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False] * 2)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t = round(t + 0.1, 10)
            last = bucket.try_acquire(t)
        self.assertAlmostEqual(t, 1.0)
        self.assertTrue(last.allowed)

    def test_ten_refills_of_0_1_at_rate_1_leave_no_extra_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.try_acquire(0.0)
        for i in range(1, 11):
            bucket.try_acquire(i * 0.1)
        # The 10 refills produced exactly one token, which was just spent at t=1.0.
        self.assertFalse(bucket.try_acquire(1.0).allowed)

    def test_fractional_rate_accumulates_exactly(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(10 / 3)
        self.assertTrue(decision.allowed)

    def test_remaining_tokens_track_partial_refill(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=4)
        for _ in range(4):
            bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_sliding_window_fractional_window_is_exact(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        # Previous window still counts fully at the boundary (estimate 1).
        denied = counter.try_acquire(0.3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3, places=12)
        self.assertTrue(counter.try_acquire(0.3 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_denied_bucket_request_is_never_told_zero(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_bucket_retry_after_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=0.25, capacity=1)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(1.0)
        self.assertAlmostEqual(denied.retry_after_s, 3.0)

    def test_request_after_exactly_retry_after_is_admitted(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.7):
            for start in (0.0, 1e9 + 0.3, 1.7e12 + 0.1):
                bucket = TokenBucket(rate=rate, capacity=1)
                bucket.try_acquire(start)
                denied = bucket.try_acquire(start)
                self.assertFalse(denied.allowed)
                retry_time = start + denied.retry_after_s
                self.assertTrue(
                    bucket.try_acquire(retry_time).allowed,
                    msg=f"rate={rate} start={start} retry={denied.retry_after_s}",
                )

    def test_sliding_window_request_after_exactly_retry_after_is_admitted(self) -> None:
        for window in (1.0, 0.3, 2.7):
            for start in (0.0, 1e9 + 0.3, 1.7e12 + 0.1):
                counter = SlidingWindowCounter(limit=2, window_s=window)
                counter.try_acquire(start)
                counter.try_acquire(start)
                denied = counter.try_acquire(start)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retry_time = start + denied.retry_after_s
                self.assertTrue(
                    counter.try_acquire(retry_time).allowed,
                    msg=f"window={window} start={start} retry={denied.retry_after_s}",
                )

    def test_sliding_window_retry_points_into_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        for _ in range(3):
            counter.try_acquire(0.0)
        denied = counter.try_acquire(0.0)
        # Next window starts at t=10 with previous=3, so only 2 slots of
        # headroom: estimate drops to 2 at elapsed = 10 * (1 - 2/3) = 10/3.
        self.assertAlmostEqual(denied.retry_after_s, 10 + 10 / 3, places=9)

    def test_sliding_window_previous_window_weight_decays(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            counter.try_acquire(0.0)
        # Halfway into the next window the previous window contributes 8 * 0.5
        # = 4, so 6 more requests fit (estimate 4 + c <= 9) and the 7th is denied.
        allowed = [counter.try_acquire(15.0).allowed for _ in range(7)]
        self.assertEqual(allowed, [True] * 6 + [False])

    def test_sliding_window_previous_window_weighting(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            counter.try_acquire(0.0)
        # At t=10 the previous window still counts fully: 8 + 1 <= 10 twice.
        self.assertTrue(counter.try_acquire(10.0).allowed)
        self.assertTrue(counter.try_acquire(10.0).allowed)
        denied = counter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # estimate = 8 * (10 - e)/10 + 2 <= 9 when e >= 1.25, so retry after 1.25.
        self.assertAlmostEqual(denied.retry_after_s, 1.25, places=9)

    def test_sliding_window_skipped_window_clears_history(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        self.assertTrue(counter.try_acquire(5.0).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)


class TestTraceSimulation(unittest.TestCase):
    def test_token_bucket_trace_reports_decisions_and_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate_token_bucket(trace, rate=1.0, capacity=2)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertEqual(result.decisions[0].timestamp, 0.0)
        self.assertGreater(result.decisions[2].retry_after_s, 0.0)

    def test_sliding_window_trace_reports_decisions_and_stats(self) -> None:
        trace = [0.0, 1.0, 2.0, 3.0]
        result = simulate_sliding_window(trace, limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_trace_with_non_monotonic_timestamp_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0, 2.0, 1.0], limit=1, window_s=1.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_capacity_below_one(self) -> None:
        for capacity in (0, -2, 0.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate="1.0", capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)

    def test_sliding_window_rejects_invalid_limit(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_invalid_window(self) -> None:
        for window in (0, -1.0, float("nan"), float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("inf"))

    def test_decreasing_timestamp_is_rejected_by_limiters(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_equal_timestamps_are_monotonic(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.try_acquire(5.0)
        bucket.try_acquire(5.0)


if __name__ == "__main__":
    unittest.main()
