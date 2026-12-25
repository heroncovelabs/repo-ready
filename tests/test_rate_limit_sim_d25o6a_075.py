import unittest

from repo_ready.rate_limit_sim_d25o6a_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertEqual(result.max_consecutive_rejections, 2)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        decision = bucket.try_acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        # Many tiny steps accumulate exactly one token.
        for step in range(1, 10):
            self.assertFalse(bucket.try_acquire(0.1 + step * 0.01).allowed)
        self.assertTrue(bucket.try_acquire(0.2).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=1)
        denied = bucket.try_acquire(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        invalid = [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]
        for rate, capacity in invalid:
            with self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3)

    def test_non_monotonic_timestamps(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.try_acquire(9.0).allowed)
        # At t=15 the previous window weighs 0.5: estimate 2, so 2 more fit.
        self.assertTrue(limiter.try_acquire(15.0).allowed)
        decision = limiter.try_acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(9.0)
        denied = limiter.try_acquire(12.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e / 10) + 1 <= 4, i.e. e >= 2.5 -> wait 0.5 s.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.try_acquire(12.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)
        denied = limiter.try_acquire(4.0)
        # Next window starts in 6 s; 2 * (1 - d / 10) + 1 <= 2 needs d = 5 s.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.try_acquire(0.5).allowed)
        self.assertEqual(limiter.try_acquire(5.0).remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.0), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # State untouched: the full bucket still admits a request.
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_invalid_trace_values(self) -> None:
        for trace in ([float("inf")], ["1.0"], [None]):
            with self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), trace)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.25, 1.7, 1.7, 1.7, 1.7, 3.0]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
