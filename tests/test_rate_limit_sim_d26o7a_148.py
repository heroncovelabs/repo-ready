import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d26o7a_148 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_starts_full_and_absorbs_burst_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        results = [bucket.try_acquire(0.0) for _ in range(5)]
        self.assertTrue(all(d.allowed for d in results))
        self.assertEqual(results[-1].remaining, 0.0)

    def test_token_bucket_denies_request_beyond_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        for _ in range(5):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(window_s=10.0, limit=4)
        decisions = [window.try_acquire(1.0) for _ in range(4)]
        self.assertTrue(all(d.allowed for d in decisions))
        self.assertFalse(window.try_acquire(1.0).allowed)

    def test_sliding_window_weights_previous_window_by_overlap(self) -> None:
        window = SlidingWindowCounter(window_s=10.0, limit=10)
        for _ in range(8):
            window.try_acquire(0.0)
        # At t=15 the previous window (8 requests) overlaps 50%: estimate 4.
        # Admitting 6 more brings the estimate to 10, the limit.
        for _ in range(6):
            self.assertTrue(window.try_acquire(15.0).allowed)
        self.assertFalse(window.try_acquire(15.0).allowed)

    def test_simulate_burst_stats_are_aggregated(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        result = simulate(bucket, [0.0] * 5)
        self.assertEqual(result.requests, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 0.4)
        self.assertEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False],
        )


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        now = 0.0
        for _ in range(10):
            now += 0.1
        self.assertTrue(bucket.try_acquire(now).allowed)

    def test_refill_at_rate_0_3_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        # Ten tenths of a second at 0.3 tokens/s is exactly 0.3 tokens.
        decision = bucket.try_acquire(1.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0.3)

    def test_refill_at_rate_1_1_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=10.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        # One second at 1.1 tokens/s refills exactly 1.1 tokens: one request
        # is admitted and 0.1 tokens remain.
        decision = bucket.try_acquire(1.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.1)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=5.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestRetryAfter(unittest.TestCase):
    def test_token_bucket_retry_is_never_zero_when_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)

    def test_token_bucket_retry_admits_exactly_at_return_time_rate_0_3(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.try_acquire(0.0 + denied.retry_after_s).allowed)

    def test_token_bucket_retry_admits_exactly_at_return_time_rate_1_1(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertTrue(bucket.try_acquire(denied.retry_after_s).allowed)

    def test_token_bucket_retry_admits_at_large_timestamp(self) -> None:
        start = 1_700_000_000.1
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0, start_s=start)
        bucket.try_acquire(start)
        denied = bucket.try_acquire(start)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(start + denied.retry_after_s).allowed)

    def test_token_bucket_request_before_retry_is_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(denied.retry_after_s / 2).allowed)

    def test_token_bucket_retry_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=5.0)
        denied = simulate(bucket, [(0.0, 5.0), (0.0, 3.0)]).decisions[1]
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.75)

    def test_sliding_window_retry_admits_exactly_at_return_time(self) -> None:
        window = SlidingWindowCounter(window_s=10.0, limit=3)
        for _ in range(3):
            window.try_acquire(0.0)
        denied = window.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.try_acquire(0.0 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_points_into_next_window(self) -> None:
        window = SlidingWindowCounter(window_s=10.0, limit=2)
        window.try_acquire(1.0)
        window.try_acquire(1.0)
        # Previous window holds 2 requests, so a request at 10.0 must wait
        # until the estimate drops below the limit at 10 + 10*(1/2) = 15.
        denied = window.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 5.0)
        self.assertTrue(window.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admits_at_large_timestamp_rate_1_1_window(self) -> None:
        start = 1_600_000_000.3
        window = SlidingWindowCounter(window_s=1.1, limit=2, start_s=start)
        window.try_acquire(start)
        window.try_acquire(start)
        denied = window.try_acquire(start)
        self.assertFalse(denied.allowed)
        self.assertTrue(window.try_acquire(start + denied.retry_after_s).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0, 0.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1.0)

    def test_token_bucket_rejects_cost_above_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)

    def test_token_bucket_rejects_non_positive_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=cost)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window_s in (0, -1.0):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(window_s=window_s, limit=1)

    def test_sliding_window_rejects_non_positive_or_non_integer_limit(self) -> None:
        for limit in (0, -3, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(window_s=1.0, limit=limit)

    def test_non_finite_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for timestamp in (float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                bucket.try_acquire(timestamp)

    def test_non_finite_start_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(window_s=1.0, limit=1, start_s=float("nan"))


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_on_limiter_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_decreasing_timestamp_on_window_raises(self) -> None:
        window = SlidingWindowCounter(window_s=1.0, limit=1)
        window.try_acquire(5.0)
        with self.assertRaises(ValueError):
            window.try_acquire(4.0)

    def test_request_before_start_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_non_monotonic_trace_fails_closed_without_mutating_limiter(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # Nothing was applied, so the full burst is still available.
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_malformed_trace_item_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [(0.0, 1.0, 2.0)])
        with self.assertRaises(ValueError):
            simulate(bucket, [(0.0, -1.0)])


class TestNoWallClock(unittest.TestCase):
    def test_limiters_never_read_wall_clock(self) -> None:
        def forbidden(*_args: object, **_kwargs: object) -> float:
            raise AssertionError("wall clock must not be read")

        with mock.patch("time.time", forbidden), mock.patch(
            "time.monotonic", forbidden
        ):
            bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
            bucket.try_acquire(0.0)
            window = SlidingWindowCounter(window_s=1.0, limit=1)
            window.try_acquire(0.0)
            result = simulate(window, [0.0, 0.5, 1.0])
        self.assertEqual(result.requests, 3)
        self.assertIsInstance(result.decisions[0], Decision)


if __name__ == "__main__":
    unittest.main()
