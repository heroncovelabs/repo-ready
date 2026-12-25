import unittest

from repo_ready.rate_limit_sim_d25o6a_048 import (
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

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        early = bucket.acquire(9.99)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.999)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.7 / 3.0)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).acquire(0.0).retry_after_s, 0.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        self.assertAlmostEqual(bucket.acquire(0.0, cost=1.5).remaining, 0.5)
        denied = bucket.acquire(0.0, cost=1.5)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(ts).allowed)
        # At t=15 the previous window still overlaps by half: 4 * 0.5 = 2.
        self.assertAlmostEqual(limiter.acquire(15.0).remaining, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(ts)
        limiter.acquire(15.0)
        limiter.acquire(15.0)
        denied = limiter.acquire(15.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 2 + 1 <= 4, so f >= 0.75, i.e. t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * (1 - f) + 1 <= 2, so f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_long_idle_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.0).remaining, 0.0)
        self.assertTrue(limiter.acquire(7.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_constructor_parameters(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_decreasing_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_non_monotonic_trace_fails_before_applying(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (-1.0, float("nan"), float("inf"), None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1.0), [bad])

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0).acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0).acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3.0)

    def test_empty_trace(self) -> None:
        stats = simulate(TokenBucket(1.0, 1.0), []).stats
        self.assertEqual((stats.total, stats.rejected, stats.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
