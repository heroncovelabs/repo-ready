import unittest

from repo_ready.rate_limit_sim_d25o3_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_matches_refill_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=1)
        self.assertTrue(bucket.attempt(0.0).allowed)
        denied = bucket.attempt(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertFalse(bucket.attempt(0.49).allowed)
        self.assertTrue(bucket.attempt(0.5).allowed)

    def test_retry_after_honours_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=8)
        bucket.attempt(0.0, cost=8)
        denied = bucket.attempt(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)

    def test_refill_precision_over_many_small_steps(self) -> None:
        trace = [0.0] + [round(0.1 * k, 10) for k in range(1, 10)] + [1.0]
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True] + [False] * 9 + [True])
        self.assertAlmostEqual(result.decisions[-2].retry_after_s, 0.1)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=3)
        bucket.attempt(0.0, cost=3)
        self.assertAlmostEqual(bucket.attempt(0.15).remaining, 0.5)
        self.assertEqual(bucket.attempt(100.0).remaining, 2)

    def test_invalid_parameters(self) -> None:
        cases = [
            (0, 1),
            (-1, 1),
            (1, 0),
            (1, -2),
            (float("nan"), 1),
            (1, float("inf")),
            (True, 1),
            ("1", 1),
        ]
        for rate, capacity in cases:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost_and_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.attempt(0.0, cost=cost)
        for ts in (-1.0, float("nan"), float("inf")):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.attempt(ts)
        bucket.attempt(5.0)
        with self.assertRaises(ValueError):
            bucket.attempt(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60), [0.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        for _ in range(10):
            limiter.attempt(0.0)
        denied = limiter.attempt(30.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 36.0)
        self.assertFalse(limiter.attempt(65.9).allowed)
        allowed = limiter.attempt(66.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.attempt(5.0)
        denied = limiter.attempt(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.attempt(11.0).allowed)

    def test_weighted_estimate_and_remaining(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(4):
            limiter.attempt(1.0)
        decision = limiter.attempt(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 4 * 0.75 - 1)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.attempt(0.0)
        limiter.attempt(0.0)
        self.assertFalse(limiter.attempt(0.5).allowed)
        self.assertEqual(limiter.attempt(2.0).remaining, 1)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (1, float("nan")), (False, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        with self.assertRaises(ValueError):
            limiter.attempt(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 3)
        self.assertIsNone(bucket.last_timestamp)

    def test_invalid_trace_values(self) -> None:
        for trace in ([0.0, float("nan")], [-1.0], ["1"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1), trace)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.25, 0.9, 1.4, 1.4, 3.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
