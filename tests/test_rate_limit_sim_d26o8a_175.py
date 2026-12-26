import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_175 import (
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
        decision = bucket.request(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.request(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_is_sufficient_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        self.assertTrue(bucket.request(1.0).allowed)
        denied = bucket.request(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1.0 - 0.3) / 3.0)
        self.assertTrue(bucket.request(1.1 + denied.retry_after_s).allowed)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_cost_validation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5, 75% of the previous window overlaps: estimate = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * 0.9 = 3.6; need prev weight <= 3 -> elapsed 25% -> t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; prev weight 2 * (1 - f) <= 1 -> f = 0.5 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.5), (math.inf, 1), (1, math.nan), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0], cost=-1)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.5, 1.5, 1.5, 3.0]
        first = simulate(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
