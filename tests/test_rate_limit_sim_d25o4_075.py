import math
import unittest

from repo_ready.rate_limit_sim_d25o4_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.2).allowed)
        # 0.3 - 0.2 is slightly below 0.1 in binary floating point.
        decision = bucket.try_acquire(0.3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_partial_refill_and_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        simulate(bucket, [0.0] * 4)
        self.assertAlmostEqual(bucket.try_acquire(0.25).remaining, 0.5)
        self.assertEqual(bucket.try_acquire(100.0).remaining, 3.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        simulate(bucket, [0.0, 0.0])
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.try_acquire(0.0, cost=3)
        denied = bucket.try_acquire(0.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_max_retry_after_aggregate(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(0.0, cost=cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=15 the previous window is weighted 0.5: estimate 2.0.
        decisions = simulate(limiter, [15.0, 15.0, 15.0]).decisions
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertAlmostEqual(decisions[0].remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.try_acquire(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.try_acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [4.0, 4.0])
        denied = limiter.try_acquire(6.0)
        # Next window starts at 10; it must decay half of the 2 requests.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.try_acquire(14.0).allowed)
        self.assertTrue(limiter.try_acquire(15.0).allowed)

    def test_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.try_acquire(5.5).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (math.inf, 1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=3)


class TestSimulateValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 3.0)

    def test_trace_before_limiter_time_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0, 6.0])
        self.assertEqual(limiter.current_count, 1.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.1, 0.1, 0.35, 1.2, 1.2, 1.2]
        first = simulate(TokenBucket(3.0, 2), trace)
        second = simulate(TokenBucket(3.0, 2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
