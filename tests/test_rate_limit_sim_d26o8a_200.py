import unittest

from repo_ready.rate_limit_sim_d26o8a_200 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        # 0.1 * 10 accumulates float error; ten steps of 1s must still refill one token.
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        simulate(bucket, [0.0, 0.0, 0.0])
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertFalse(bucket.request(0.2).allowed)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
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
            {"rate_per_s": "1", "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [0.0] * 4)
        # At t=15 the previous window still weighs 50%: estimate 2, so two more fit.
        result = simulate(limiter, [15.0, 15.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.decisions[1].remaining, 0.0)

    def test_old_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        result = simulate(limiter, [5.0, 5.0])
        self.assertEqual(result.allowed, 2)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [0.0] * 4)
        simulate(limiter, [15.0, 15.0])
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        # Need previous weight <= 1/4, i.e. elapsed >= 7.5s into window [10, 20).
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(17.0).allowed)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [2.0] * 4)
        denied = limiter.request(4.0)
        # Wait 6s to reach t=10, then until the 4 requests weigh at most 3: 2.5s more.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.request(12.0).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": 1, "window_s": -2},
            {"limit": 1, "window_s": float("inf")},
            {"limit": None, "window_s": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).request(0.0, cost=3)


class TestSimulateValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed_without_mutation(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=2), SlidingWindowCounter(limit=2, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 1.0, 0.5])
                self.assertIsNone(limiter.last_timestamp)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = TokenBucket(rate_per_s=1, capacity=2)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.request(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1), [bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=1), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)


if __name__ == "__main__":
    unittest.main()
