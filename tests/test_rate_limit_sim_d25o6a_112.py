import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.allow(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_denied_burst_request_reports_remaining_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_remaining_tokens_track_admissions(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        self.assertEqual(bucket.allow(0.0).remaining, 2.0)
        self.assertEqual(bucket.allow(0.0).remaining, 1.0)
        self.assertEqual(bucket.allow(0.0).remaining, 0.0)

    def test_initial_tokens_limit_first_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, initial_tokens=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.0).allowed)


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        for i in range(1, 10):
            self.assertFalse(bucket.allow(round(i * 0.1, 1)).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_refill_is_exact_at_rate_0_3(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0, initial_tokens=0.0)
        self.assertFalse(bucket.allow(3.0).allowed)  # 0.9 tokens
        self.assertTrue(bucket.allow(10.0 / 3.0).allowed)  # 0.3 * 10/3 == 1.0

    def test_refill_does_not_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.allow(0.0)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_partial_refill_is_denied_without_rounding_up(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0, initial_tokens=0.0)
        self.assertFalse(bucket.allow(0.4).allowed)  # 0.8 tokens
        self.assertTrue(bucket.allow(0.5).allowed)  # exactly 1.0 tokens


class TestTokenBucketRetryAfter(unittest.TestCase):
    def _check_retry_admits(self, rate: float, start: float) -> None:
        bucket = TokenBucket(rate=rate, capacity=1.0, start=start)
        self.assertTrue(bucket.allow(start).allowed)
        denied = bucket.allow(start)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        retry_time = start + denied.retry_after_s
        self.assertTrue(
            bucket.allow(retry_time).allowed,
            f"rate={rate} start={start} retry={denied.retry_after_s}",
        )

    def test_retry_after_admits_at_rate_0_3(self) -> None:
        self._check_retry_admits(0.3, 0.0)

    def test_retry_after_admits_at_rate_1_1(self) -> None:
        self._check_retry_admits(1.1, 0.0)

    def test_retry_after_admits_at_large_timestamp(self) -> None:
        self._check_retry_admits(0.3, 1e9)
        self._check_retry_admits(1.1, 1e9 + 0.1)

    def test_retry_after_is_never_zero_when_denied(self) -> None:
        bucket = TokenBucket(rate=1000.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_after_value_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)

    def test_admitted_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)


class TestSlidingWindowBurst(unittest.TestCase):
    def test_burst_up_to_limit_is_admitted_in_one_window(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        decisions = [counter.allow(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_previous_window_weight_decays_linearly(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.allow(0.0).allowed)
        # Start of next window: previous 10 still fully overlaps.
        self.assertFalse(counter.allow(1.0).allowed)
        # Halfway: estimate is 10 * 0.5 = 5, so five more fit.
        admitted = [counter.allow(1.5).allowed for _ in range(6)]
        self.assertEqual(admitted, [True] * 5 + [False])

    def test_fully_expired_window_is_forgotten(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for _ in range(3):
            counter.allow(0.0)
        self.assertFalse(counter.allow(0.5).allowed)
        self.assertTrue(counter.allow(2.0).allowed)

    def test_remaining_reports_estimate_headroom(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        self.assertEqual(counter.allow(0.0).remaining, 3.0)
        self.assertEqual(counter.allow(0.0).remaining, 2.0)


class TestSlidingWindowRetryAfter(unittest.TestCase):
    def _check(self, limit: float, window: float, start: float, n: int) -> None:
        counter = SlidingWindowCounter(limit=limit, window_s=window, start=start)
        for _ in range(n):
            self.assertTrue(counter.allow(start).allowed)
        denied = counter.allow(start)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(
            counter.allow(start + denied.retry_after_s).allowed,
            f"limit={limit} window={window} start={start} retry={denied.retry_after_s}",
        )

    def test_retry_admits_within_same_window(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.allow(0.0)
        self.assertFalse(counter.allow(1.0).allowed)  # previous window still weighs 10
        # estimate at 1.2 is 10 * 0.8 = 8: two more requests fit, a third does not.
        self.assertTrue(counter.allow(1.2).allowed)
        self.assertTrue(counter.allow(1.2).allowed)
        denied = counter.allow(1.2)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.allow(1.2 + denied.retry_after_s).allowed)

    def test_retry_admits_at_rate_0_3_equivalent(self) -> None:
        self._check(limit=3, window=10.0, start=0.0, n=3)  # 0.3 per second

    def test_retry_admits_at_rate_1_1_equivalent(self) -> None:
        self._check(limit=11, window=10.0, start=0.0, n=11)  # 1.1 per second

    def test_retry_admits_at_large_timestamp(self) -> None:
        self._check(limit=3, window=1.0, start=1e9, n=3)
        self._check(limit=3, window=0.7, start=1e9 + 0.1, n=3)


class TestSimulateTrace(unittest.TestCase):
    def test_decisions_are_per_request_and_aggregated(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 5.0])
        self.assertEqual(len(result.decisions), 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, False, False, True],
        )
        stats = result.stats
        self.assertEqual(stats.total, 7)
        self.assertEqual(stats.allowed, 3)
        self.assertEqual(stats.denied, 4)
        self.assertAlmostEqual(stats.rejection_rate, 4 / 7)
        self.assertEqual(stats.max_consecutive_denied, 4)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.total, 0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.2, 0.2, 3.0, 3.0]
        first = simulate_trace(SlidingWindowCounter(2, 1.0), trace)
        second = simulate_trace(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5.0), [0.0, 2.0, 1.0])

    def test_non_monotonic_trace_fails_closed_for_window(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(5, 1.0), [1.0, 0.5])

    def test_non_finite_timestamp_in_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5.0), [0.0, math.nan])
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(5, 1.0), [0.0, math.inf])


class TestMonotonicTimestamps(unittest.TestCase):
    def test_bucket_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        bucket.allow(10.0)
        with self.assertRaises(ValueError):
            bucket.allow(9.9)

    def test_window_rejects_backwards_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.allow(10.0)
        with self.assertRaises(ValueError):
            counter.allow(9.9)

    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        bucket.allow(3.0)
        self.assertTrue(bucket.allow(3.0).allowed)

    def test_non_finite_timestamp_rejected_by_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)
        with self.assertRaises(ValueError):
            bucket.allow(math.inf)

    def test_non_finite_timestamp_rejected_by_window(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.allow(math.nan)

    def test_bool_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            bucket.allow(True)  # type: ignore[arg-type]

    def test_string_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.allow("1.0")  # type: ignore[arg-type]

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start=math.nan)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1.0, window_s=1.0, start=math.inf)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf, -math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_bucket_rejects_non_finite_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=math.inf)

    def test_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity="2")  # type: ignore[arg-type]

    def test_bucket_rejects_initial_tokens_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=-0.1)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=2.5)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=math.nan)

    def test_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_non_positive_or_non_finite_window(self) -> None:
        for window in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_window_rejects_bool_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
