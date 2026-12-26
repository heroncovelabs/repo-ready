import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_is_continuous_and_precise(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        early = bucket.acquire(0.05)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.5)
        self.assertTrue(bucket.acquire(0.1).allowed)

    def test_refill_in_many_small_steps_accumulates(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.acquire(step * 1.0).allowed)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        trace = [0.0] * 3 + [100.0] * 4
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 6 + [False])

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decisions_have_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).acquire(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(4.0)
        # Next window starts at 10; previous weight 4 * (1 - x/10) must drop to 3.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_retry_after_when_previous_window_weight_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.acquire(9.0).allowed)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays_linearly(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_idle_gap_longer_than_window_resets_counts(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [0.0, 0.0, 0.0, 5.0, 5.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, True])


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)  # type: ignore[arg-type]
        for capacity in (0, -5, 0.5, math.nan, math.inf):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit in (0, -1, 0.5, math.nan):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0, -1.0, math.inf, None):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)  # type: ignore[arg-type]

    def test_non_monotonic_trace_rejected_before_consuming_quota(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), [bad])  # type: ignore[list-item]

    def test_backwards_acquire_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            limiter.acquire(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.acquire(4.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
