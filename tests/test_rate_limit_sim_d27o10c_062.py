import unittest

from repo_ready.rate_limit_sim_d27o10c_062 import (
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

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        decisions = [bucket.acquire(float(t)) for t in range(11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 10 + [True])
        self.assertAlmostEqual(decisions[5].remaining, 0.5)
        self.assertAlmostEqual(decisions[10].remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0, cost=3)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0, cost=2)
        denied = bucket.acquire(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": float("nan"), "capacity": 1},
            {"rate_per_s": 1, "capacity": float("inf")},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost_and_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.acquire(float("nan"))
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(limiter.acquire(5.0).allowed)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(11.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - f) + 1 <= 4, i.e. f >= 0.25 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.acquire(1.0)
        limiter.acquire(1.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; needs 2 * (1 - f) + 1 <= 2 -> f = 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.acquire(0.5).allowed)
        self.assertTrue(limiter.acquire(2.1).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1), (1, 0), (-1, 1), (1, float("nan")), ("3", 1)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_weighted_trace_and_stats(self) -> None:
        trace = [(0.0, 2.0), (0.0, 2.0), (0.5, 1.0), (2.0, 2.0)]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before any quota is consumed.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_trace_entries(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        for trace in ([(0.0, 0.0)], [(0.0, 3.0)], [(0.0,)], ["1.0"], [float("inf")]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(limiter, trace)


if __name__ == "__main__":
    unittest.main()
