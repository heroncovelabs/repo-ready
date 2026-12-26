import unittest

from repo_ready.rate_limit_sim_d26o7c_024 import (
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
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        early = bucket.try_acquire(0.05)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.5)
        self.assertTrue(bucket.try_acquire(0.1).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.try_acquire(1.0)
        bucket.try_acquire(1.0)
        denied = bucket.try_acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.try_acquire(1.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.try_acquire(t).allowed)
        # At t=15 half of the previous window overlaps: estimate = 4 * 0.5 = 2.
        decision = limiter.try_acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.try_acquire(t)
        limiter.try_acquire(15.0)
        limiter.try_acquire(15.0)
        denied = limiter.try_acquire(15.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - f) + 2 + 1 <= 4, i.e. f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(4.0)
        limiter.try_acquire(4.0)
        denied = limiter.try_acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window: 2 * (1 - f) + 1 <= 2, i.e. f >= 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.try_acquire(4.0 + denied.retry_after_s).allowed)

    def test_old_windows_expire(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(0.0)
        decision = limiter.try_acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (1, float("nan")), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(float("inf"))


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Limiter state is untouched, so the full bucket admits a request.
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.2, 1.5, 1.5, 1.5, 3.0]
        first = simulate(TokenBucket(2.0, 3.0), trace)
        second = simulate(TokenBucket(2.0, 3.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
