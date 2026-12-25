import unittest

from repo_ready.rate_limit_sim_d24e1_354 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=10)
        self.assertTrue(bucket.request(0.0).allowed)
        for i in range(1, 11):
            decision = bucket.request(i * 0.1)
            self.assertTrue(decision.allowed, f"request {i} at {i * 0.1}")
            self.assertEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate_per_s=2)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=4)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("inf"), 1),
                               (1, float("nan")), (True, 1), ("1", 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(result.rejected, 2)
        # Denied at t=1 with a full current window: wait 9s to the next
        # window, then until the 3 carried requests weigh at most 2.
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 9 + 10 / 3)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        denied = limiter.request(12.5)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 + 1 <= 4, i.e. e = 5: wait 2.5s.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_is_sufficient_after_burst(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1)
        for _ in range(3):
            limiter.request(0.3)
        denied = limiter.request(0.3)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.request(0.3 + denied.retry_after_s).allowed)

    def test_counts_expire_after_two_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1), (1, float("inf"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_non_numeric_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0, "1"])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.decisions, ())


if __name__ == "__main__":
    unittest.main()
