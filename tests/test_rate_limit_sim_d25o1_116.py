import unittest

from repo_ready.rate_limit_sim_d25o1_116 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + decision.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        decision = bucket.acquire(0.0, cost=3)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)
        self.assertEqual(simulate(bucket, []).stats.max_retry_after_s, 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.4, 1.2, 1.2, 1.2]
        first = simulate(TokenBucket(2.0, 2), trace)
        second = simulate(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.stats.rejected, 2)

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(5.0)
        # At t=12.5 the previous window counts 10 * 0.75 = 7.5.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(5.0)
        decision = limiter.acquire(10.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)
        self.assertFalse(limiter.acquire(10.9).allowed)
        self.assertTrue(limiter.acquire(10.0 + decision.retry_after_s).allowed)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(2.0)
        decision = limiter.acquire(3.0)
        self.assertFalse(decision.allowed)
        # Next window starts at 10; the previous count 4 must decay to 3 by t=12.5.
        self.assertAlmostEqual(decision.retry_after_s, 9.5)
        self.assertTrue(limiter.acquire(3.0 + decision.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.5), ("5", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.acquire(0.0, cost=cost)

    def test_non_monotonic_trace_rejected_before_applying(self) -> None:
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_non_monotonic_acquire_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.acquire(5.0)
        with self.assertRaises(ValueError):
            limiter.acquire(4.0)

    def test_invalid_timestamps(self) -> None:
        for t in (-1.0, float("nan"), float("inf"), "1", None):
            with self.subTest(t=t), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 2), [t])


if __name__ == "__main__":
    unittest.main()
