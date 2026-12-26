import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.try_acquire(0.2 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1.0).try_acquire(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1  # Accumulated float drift leaves t just below 1.0.
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0)
        self.assertEqual(bucket.try_acquire(0.0, cost=3.0).remaining, 1.0)
        denied = bucket.try_acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60.0), [0.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        for _ in range(10):
            limiter.try_acquire(0.0)
        denied = limiter.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 60 s; the old count must decay to 9 by 66 s.
        self.assertAlmostEqual(denied.retry_after_s, 66.0)
        self.assertFalse(limiter.try_acquire(65.9).allowed)
        self.assertTrue(limiter.try_acquire(66.0).allowed)

    def test_retry_after_when_previous_window_weight_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        for _ in range(10):
            limiter.try_acquire(50.0)
        decisions = [limiter.try_acquire(90.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertAlmostEqual(decisions[-1].retry_after_s, 6.0)
        self.assertAlmostEqual(decisions[-1].remaining, 0.0)
        self.assertTrue(limiter.try_acquire(96.0).allowed)

    def test_idle_gap_clears_both_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)
        decision = limiter.try_acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 5.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 4)
        self.assertEqual(result.rejection_rate, 0.5)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 2.25, 2.25, 2.3]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-5, 1), (1, -1.0), (math.inf, 1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=cost)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0], cost=3)

    def test_non_monotonic_trace_fails_without_mutating(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.try_acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0])
        with self.assertRaises(ValueError):
            limiter.try_acquire(9.5)

    def test_invalid_timestamps(self) -> None:
        for bad in (-1.0, math.nan, math.inf, None, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
