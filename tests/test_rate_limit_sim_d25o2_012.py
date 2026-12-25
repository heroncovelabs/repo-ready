import math
import unittest

from repo_ready.rate_limit_sim_d25o2_012 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate_per_s=1.0)
        result = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=0.1)
        for _ in range(10):
            self.assertTrue(bucket.acquire(0.0).allowed)
        # 0.1 tokens/s accumulated in many small steps must reach one token at t=10.
        for step in range(1, 100):
            decision = bucket.acquire(step * 0.1)
            self.assertFalse(decision.allowed)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4.0)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertFalse(bucket.acquire(0.1 + denied.retry_after_s - 0.01).allowed)

        bucket = TokenBucket(capacity=2, refill_rate_per_s=4.0)
        bucket.acquire(0.0, cost=2)
        denied = bucket.acquire(0.1)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_retry_after_is_zero(self) -> None:
        decision = TokenBucket(capacity=1, refill_rate_per_s=1.0).acquire(0.0)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 0.0))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=10.0)
        result = simulate(limiter, [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=15 the previous window still contributes 4 * 0.5 = 2.
        allowed = simulate(limiter, [15.0, 15.0, 15.0])
        self.assertEqual([d.allowed for d in allowed.decisions], [True, True, False])
        self.assertAlmostEqual(allowed.decisions[1].remaining, 0.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - f) <= 3, i.e. f >= 0.25 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [4.0, 4.0])
        denied = limiter.acquire(6.0)
        # Next window starts at 10; needs 2 * (1 - f) <= 1, i.e. f >= 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertTrue(limiter.acquire(6.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        result = simulate(limiter, [5.0, 5.0])
        self.assertEqual(result.denied, 0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 4 + [0.5] * 3 + [3.0] * 2
        result = simulate(TokenBucket(capacity=3, refill_rate_per_s=1.0), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, False, False, True, True],
        )
        self.assertEqual((result.total, result.allowed, result.denied), (9, 5, 4))
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate_per_s=1.0), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, 1.3, 1.3, 1.31, 4.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (math.inf, 1), (1, math.nan), (True, 1), ("5", 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=capacity, refill_rate_per_s=rate)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (None, 1), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1.0)
        for cost in [0, -1, 3, math.nan]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)
        self.assertEqual(bucket.acquire(0.0, cost=2).remaining, 0.0)

    def test_non_monotonic_acquire(self) -> None:
        for limiter in (TokenBucket(2, 1.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.9)

    def test_non_monotonic_trace_fails_before_applying(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(simulate(bucket, [0.0, 0.0]).allowed, 2)

    def test_trace_earlier_than_limiter_state(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(3.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [2.0])

    def test_non_finite_timestamps(self) -> None:
        for ts in [math.nan, math.inf, "1.0"]:
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1.0), [0.0, ts])


if __name__ == "__main__":
    unittest.main()
