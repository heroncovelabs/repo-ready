import unittest

from repo_ready.rate_limit_sim_d27o10c_074 import (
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
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        ts = 0.0
        for _ in range(9):
            ts += 0.01
            self.assertFalse(bucket.try_acquire(ts).allowed)
        ts += 0.01  # ten 0.01 s steps accumulate to ~0.1 s, one full token
        decision = bucket.try_acquire(ts)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.try_acquire(0.125 + denied.retry_after_s).allowed)

    def test_denied_requests_do_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(0.0)
        for ts in (0.2, 0.4, 0.6):
            self.assertFalse(bucket.try_acquire(ts).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_invalid_parameters(self) -> None:
        cases = (
            (0, 1), (-1, 1), (1, 0), (1, -2),
            (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1),
        )
        for rate, capacity in cases:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.try_acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(12.5).allowed)

    def test_retry_after_within_same_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(5.0)
        denied = limiter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need previous weight <= 3, i.e. elapsed fraction >= 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(2.0)
        limiter.try_acquire(4.0)
        denied = limiter.try_acquire(6.0)
        self.assertFalse(denied.allowed)
        # Next window opens at 10; weight 2 * (1 - f) + 1 <= 2 needs f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(6.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(0.5)
        decision = limiter.try_acquire(2.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1), (-1, 1), (1, 0), (1, -0.5), (1, float("nan")), (None, 1)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_rejected_without_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire(2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
