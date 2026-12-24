import math
import unittest

from repo_ready.rate_limit_sim_d24a6_093 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=1 / 3, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(1.0).allowed)
        self.assertFalse(bucket.allow(2.0).allowed)
        self.assertTrue(bucket.allow(3.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.allow(0.0)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).allow(0.0).retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.inf, 1), (math.nan, 1), (1, 0), (1, 0.5), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_backwards_timestamp_raises(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_is_absorbed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=12.5 the previous window weighs 0.75: estimate 3.0, one slot left.
        self.assertTrue(limiter.allow(12.5).allowed)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # Previous weight must drop to 3/4, i.e. 2.5s into the window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(8.0)
        limiter.allow(8.0)
        denied = limiter.allow(8.0)
        # Next window starts at 10; previous count 2 must decay to 1 by t=15.
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [(0, 1), (1, 0), (1, -2), (0.5, 1), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), [0.0, 0.0, 0.0, 0.5, 2.0])
        self.assertEqual(result.total_requests, 5)
        self.assertEqual(result.allowed_count, 3)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.7, 1.7, 3.0]
        first = simulate(SlidingWindowCounter(2, 1.0), trace)
        second = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)

    def test_invalid_trace_fails_closed_without_touching_limiter(self) -> None:
        for trace in ([1.0, 0.5], [0.0, math.nan], [math.inf], ["1"]):
            with self.subTest(trace=trace):
                bucket = TokenBucket(1.0, 1)
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
                self.assertTrue(bucket.allow(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
