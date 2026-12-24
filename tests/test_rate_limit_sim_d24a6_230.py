import math
import unittest

from repo_ready.rate_limit_sim_d24a6_230 import SlidingWindowCounter, TokenBucket, simulate


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_is_precise_and_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertAlmostEqual(bucket.acquire(1.0, cost=0.25).remaining, 0.25)
        self.assertFalse(bucket.acquire(1.9).allowed)
        decision = bucket.acquire(2.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertAlmostEqual(bucket.acquire(100.0).remaining, 1.0)

    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s + 1e-9).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).acquire(3.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in [0, -1, 3]:
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost=cost)

    def test_timestamp_going_backwards_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.999)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_is_absorbed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5 the previous window still weighs 0.75, i.e. 3 of 4 units.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertAlmostEqual(limiter.acquire(5.0).remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        limiter.acquire(12.5)
        denied = limiter.acquire(12.5)
        # Needs previous weight 4 * w <= 2, i.e. w <= 0.5 at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(15.0 + 1e-9).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        # Next window starts at 10; the carried count of 2 must decay to 1 by t=15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0 + 1e-9).allowed)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window_s in [(0, 1), (-3, 1), (1, 0), (1, -1.5), (1, math.nan), (math.inf, 1)]:
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window_s)

    def test_cost_above_limit_raises(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_timestamps_raise(self) -> None:
        for trace in [[-1.0], [math.nan], [math.inf], ["0"]]:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_empty_trace_has_zero_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_aggregates_rejections(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, False, True, True, False],
        )
        self.assertEqual((result.allowed, result.rejected), (4, 4))
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
