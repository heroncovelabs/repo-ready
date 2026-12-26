import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(9.9).allowed)
        decision = bucket.try_acquire(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(100.0).remaining, 2.0)

    def test_retry_after_is_exact_and_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.1)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).try_acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost_raises(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.try_acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(12.5).allowed)

    def test_retry_after_when_previous_window_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        denied = limiter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * (1 - e/10) must drop to 3, i.e. e = 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(4.0)
        limiter.try_acquire(4.0)
        denied = limiter.try_acquire(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - e/10) <= 1 needs e = 5, so t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(6.0 + denied.retry_after_s).allowed)

    def test_gap_of_two_windows_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.try_acquire(0.0).allowed)
        decision = limiter.try_acquire(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (1, math.nan), ("3", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_cost_above_limit_raises(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=3)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The whole trace is validated first, so no tokens were consumed.
        self.assertEqual(bucket.tokens, 5.0)

    def test_non_finite_timestamp_raises(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_limiter_rejects_backwards_timestamp(self) -> None:
        limiter = SlidingWindowCounter(5, 1.0)
        limiter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire(2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.7, 1.2, 1.2, 5.0]
        first = simulate(TokenBucket(2.0, 2), trace)
        second = simulate(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
