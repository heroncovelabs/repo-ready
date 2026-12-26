import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(9.99).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_many_small_steps(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=1, initial_tokens=0)
        for step in range(10):
            self.assertFalse(bucket.allow(step * 0.01).allowed)
        self.assertTrue(bucket.allow(0.1).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=100.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.allow(0.25 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4, initial_tokens=1)
        denied = bucket.allow(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(bucket.allow(2.0, cost=3).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=capacity)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2).allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2).allow(0.0, cost=3)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=15 half the previous window remains: estimate 2, so 2 allowed.
        self.assertTrue(limiter.allow(15.0).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)
        self.assertFalse(limiter.allow(15.0).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(11.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 <= 4, so e = 2.5 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.allow(12.4).allowed)
        self.assertTrue(limiter.allow(12.5).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(4.0)
        # Next window starts at 10; need 2 * (1 - e/10) + 1 <= 2, so e = 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_skipped_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.allow(0.5)
        self.assertTrue(limiter.allow(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -1), (math.inf, 1), (1, "1")]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).allow(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_trace_earlier_than_limiter_history_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1)
        limiter.allow(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0, 11.0])

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1, capacity=1), [0.0, math.inf])

    def test_empty_trace_stats(self) -> None:
        stats = simulate(TokenBucket(rate=1, capacity=1), []).stats
        self.assertEqual((stats.total, stats.rejected, stats.rejection_rate), (0, 0, 0.0))

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.stats.max_retry_after_s, 2.0)
        self.assertEqual(result.stats.rejected, 2)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 1.7, 1.7, 1.7, 3.2]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
