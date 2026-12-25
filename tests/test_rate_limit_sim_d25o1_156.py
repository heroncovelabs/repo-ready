import unittest

from repo_ready.rate_limit_sim_d25o1_156 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        early = bucket.request(0.09)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.9)
        self.assertTrue(bucket.request(0.1).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_for_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=4)
        self.assertAlmostEqual(denied.retry_after_s, 3.0)
        self.assertEqual(denied.remaining, 1.0)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1),
                               (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        # At t=12.5 the previous window still weighs 0.75: estimate 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        self.assertTrue(limiter.request(12.5).allowed)
        denied = limiter.request(12.5)
        # Needs previous * weight <= 2, i.e. weight 0.5 at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(5.0)
        limiter.request(5.0)
        denied = limiter.request(5.0)
        # Next window starts at 10 with previous=2; weight must drop to 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        self.assertFalse(limiter.request(14.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(2.0).remaining, 0.0)
        self.assertTrue(limiter.request(4.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # No request was applied, so the full bucket still allows one request.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_last_seen_timestamp_fails(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_invalid_trace_values(self) -> None:
        for trace in ([float("inf")], ["1.0"], [None]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_stats_are_deterministic(self) -> None:
        trace = [0.0] * 4 + [0.5] * 3 + [3.0] * 4
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(first, second)
        self.assertEqual(first.allowed, 6)
        self.assertEqual(first.rejected, 5)
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
