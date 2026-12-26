import unittest

from repo_ready.rate_limit_sim_d25o6b_160 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        decision = bucket.request(0.15)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.request(0.2)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.9)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 75%: estimate 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Needs previous weight <= 3/4, reached at 2.5s into the window.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        self.assertFalse(denied.allowed)
        # 4s to the next window, then 5s until the old count decays to 1.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.5).allowed)
        self.assertTrue(limiter.request(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (1, float("nan")), ("3", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        limiter = SlidingWindowCounter(2, 1)
        with self.assertRaises(ValueError):
            limiter.request(0.0, cost=5)
        with self.assertRaises(ValueError):
            limiter.request(float("inf"))
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.0)


class TestSimulate(unittest.TestCase):
    def test_trace_with_costs_and_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 3), [(0.0, 2), (0.0, 2), (1.0, 2)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1), [(0.0, 1, 2)])

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 1.7, 1.7, 1.75]
        first = simulate(TokenBucket(2.5, 2), trace)
        second = simulate(TokenBucket(2.5, 2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
