import unittest

from repo_ready.rate_limit_sim_d25o5_012 import (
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
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.05).allowed)
        decision = bucket.request(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)
        # Many tiny steps accumulate to exactly one token.
        for step in range(1, 10):
            self.assertFalse(bucket.request(0.1 + step * 0.01).allowed)
        self.assertTrue(bucket.request(0.2).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.request(0.0, cost=4)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 the previous window weighs 50%: estimate 2, so two more fit.
        self.assertTrue(limiter.request(15.0).allowed)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) <= 3 -> f = 0.25 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(4.0)
        # Next window starts at 10; need 2 * (1 - f) <= 1 -> f = 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_idle_gap_clears_history(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(2.5)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 4 + [0.5] * 4 + [3.0] * 4
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False, False, False, True, True, True, False],
        )
        self.assertEqual(result.allowed, 7)
        self.assertEqual(result.rejected, 5)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # The rejected trace must not have consumed any tokens.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_older_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0])

    def test_invalid_timestamp_type_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0, "1.0"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
