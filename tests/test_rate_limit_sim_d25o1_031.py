import unittest

from repo_ready.rate_limit_sim_d25o1_031 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=10, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True] * 5 + [False] * 2,
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=1)
        self.assertTrue(bucket.check(0.0).allowed)
        denied = bucket.check(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_tolerates_float_error(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=5, initial_tokens=0)
        self.assertAlmostEqual(bucket.check(0.0).retry_after_s, 0.1)
        self.assertTrue(bucket.check(0.1).allowed)
        # 0.3 - 0.1 is slightly below 0.2 in binary floating point.
        self.assertTrue(bucket.check(0.3).allowed)
        self.assertTrue(bucket.check(0.3).allowed)
        self.assertFalse(bucket.check(0.3).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        bucket.check(0.0)
        decision = bucket.check(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=4)
        self.assertTrue(bucket.check(0.0, cost=3).allowed)
        denied = bucket.check(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": float("nan"), "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": 1, "capacity": float("inf")},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.check(float("nan"))

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=2), [1.0, 2.0, 1.5])


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0, 1, 2, 3, 4])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, True, False],
        )
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.2)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for ts in (0, 1, 2, 3):
            limiter.check(ts)
        denied = limiter.check(4)
        self.assertFalse(denied.allowed)
        # At t=12.5 the previous window weighs 0.75 * 4 = 3, leaving room for 1.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.check(12.4).allowed)
        self.assertTrue(limiter.check(4 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for ts in (0, 1, 2, 3):
            limiter.check(ts)
        self.assertTrue(limiter.check(12.5).allowed)
        denied = limiter.check(13)
        self.assertFalse(denied.allowed)
        # Estimate 4 * 0.7 + 1 = 3.8; the previous weight must drop to 0.5.
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.check(13 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_both_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.check(0.0)
        limiter.check(0.5)
        result = simulate(limiter, [5.0, 5.0, 5.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.max_retry_after_s, 1.5)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": 1, "window_s": -1},
            {"limit": "5", "window_s": 1},
            {"limit": 1, "window_s": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

        limiter = SlidingWindowCounter(limit=2, window_s=1)
        with self.assertRaises(ValueError):
            limiter.check(0.0, cost=3)
        with self.assertRaises(ValueError):
            limiter.check(float("-inf"))

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=2, window_s=1), [0.0, -0.1])


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.05, 0.2, 0.2, 0.2, 1.0]
        first = simulate(TokenBucket(rate_per_s=5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=5, capacity=2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
