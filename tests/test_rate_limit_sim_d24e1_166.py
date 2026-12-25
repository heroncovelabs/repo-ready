import unittest

from repo_ready.rate_limit_sim_d24e1_166 import (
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
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for t in (1.0, 5.0, 9.9):
            self.assertFalse(bucket.request(t).allowed)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_honours_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(bucket.request(2.0, cost=3).allowed)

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

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 half the previous window overlaps: estimate = 4 * 0.5 = 2.
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * 0.9 = 3.6 drops to 3 once 25% of the window has elapsed.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(3.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10 with previous=2; needs weight <= 1 at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_stale_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.request(0.0).allowed)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": -2, "window_s": 1},
            {"limit": 1, "window_s": 0},
            {"limit": 1, "window_s": float("nan")},
            {"limit": "5", "window_s": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_non_monotonic_request_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.999)
        with self.assertRaises(ValueError):
            limiter.request(3.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed, so the full bucket still admits a request.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, float("inf")])

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0], cost=-1)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 2.0, 2.0, 2.1]
        first = simulate(TokenBucket(rate_per_s=1, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=1, capacity=3), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, True, False, False, True, True, False, False],
        )
        self.assertEqual(first.rejected, 4)
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
