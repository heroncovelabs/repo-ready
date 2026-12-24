import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(9.999).allowed)
        # 0.1 * 10 accumulated across uneven steps must still yield one token.
        self.assertTrue(bucket.acquire(10.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.acquire(0.125 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.acquire(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=2, initial_tokens=-1)

    def test_invalid_cost_and_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in [0, -1, 3]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)
        with self.assertRaises(ValueError):
            bucket.acquire(float("nan"))
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        allowed = limiter.acquire(12.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * (1 - f) + 1 <= 4 requires f >= 0.25, i.e. t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - f) + 1 <= 2 requires f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.acquire(0.5).allowed)
        self.assertTrue(limiter.acquire(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -0.5), (1, float("nan")), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 5.0)

    def test_trace_before_limiter_history_fails_closed(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0, 11.0])
        self.assertEqual(limiter.last_timestamp, 10.0)

    def test_non_finite_trace_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, float("inf")])

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0], cost=0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 1.5, 1.6, 1.7, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
