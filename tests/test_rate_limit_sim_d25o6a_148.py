import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_148 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.05).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_fractional_rate_refills_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=1 / 3, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(2.999).allowed)
        self.assertTrue(bucket.acquire(3.0).allowed)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4, places=9)
        self.assertAlmostEqual(denied.remaining, 0.2, places=9)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        bucket.acquire(0.0, cost=3)
        denied = bucket.acquire(0.0, cost=3)
        self.assertEqual(denied.retry_after_s, 2.0)
        self.assertTrue(bucket.acquire(2.0, cost=3).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0), Decision(0.0, True, 0.0, 0.0))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_retry_after_within_same_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # Window [10, 20): previous=4, so one slot frees once weight <= 3/4.
        denied = limiter.acquire(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5, places=9)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(2.0)
        limiter.acquire(3.0)
        denied = limiter.acquire(4.0)
        # Next window starts at 10 with previous=2; needs weight <= 1/2 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0, places=9)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_weighted_estimate_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.acquire(0.5)
        # Previous window weighted by 0.75 -> estimate 7.5 before this request.
        decision = limiter.acquire(1.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5, places=9)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(2.0), Decision(2.0, True, 0.0, 0.0))


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(result, SimulationResult((), 0, 0, 0, 0.0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, 1.3, 1.3, 1.31, 4.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1),
                               (1, math.inf), (True, 1), ("1", 1), (None, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.0), (1, math.nan), (False, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_acquire_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.acquire(5.0)
            with self.assertRaises(ValueError):
                limiter.acquire(4.999)

    def test_rejects_non_finite_or_non_numeric_timestamps(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), [bad])

    def test_rejects_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=cost)


if __name__ == "__main__":
    unittest.main()
