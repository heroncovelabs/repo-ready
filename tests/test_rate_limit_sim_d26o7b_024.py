import unittest

from repo_ready.rate_limit_sim_d26o7b_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(0.05).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)
        self.assertAlmostEqual(bucket.acquire(0.125).remaining, 0.25, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_for_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.acquire(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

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

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.acquire(float("nan"))
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 8.0 + 10.0 / 3)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.acquire(5.0).allowed)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        denied = limiter.acquire(12.5)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - e/10) + 1 + 1 <= 4, i.e. e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(12.5 + denied.retry_after_s).allowed)

    def test_gap_resets_previous_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.1)
        limiter.acquire(0.2)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)

    def test_retry_after_then_allowed(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=3.0)
        trace = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        result = simulate(limiter, trace)
        denied = result.decisions[5]
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertEqual(result.max_retry_after_s, max(d.retry_after_s for d in result.decisions))
        self.assertTrue(limiter.acquire(0.6 + result.decisions[6].retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-2, 1.0), (1, 0.0), (1, -1.0), (1, float("nan"))):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            limiter.acquire(0.0, cost=5)
        limiter.acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.acquire(2.0)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was not touched, so it still allows an early request.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_numeric_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, "1"])  # type: ignore[list-item]

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.31, 0.9, 1.7, 1.7, 1.7, 4.0]
        first = simulate(TokenBucket(rate_per_s=2.5, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=2.5, capacity=3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
