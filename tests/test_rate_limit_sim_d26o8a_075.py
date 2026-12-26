import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.05).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.31, 1.7, 1.7, 1.7, 1.7]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.denied, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(t).allowed)
        # At t=12.5 the previous window still weighs 0.75 -> estimate 3.0.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        limiter.acquire(12.5)
        denied = limiter.acquire(13.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 + 1 <= 4 -> e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.acquire(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.2, 0.4])
        denied = limiter.acquire(0.5)
        # Next window: 2 * (1 - e) + 1 <= 2 -> e >= 0.5 -> t = 1.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertFalse(limiter.acquire(1.4).allowed)
        self.assertTrue(limiter.acquire(1.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_cost_validation(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1, 2).acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2).acquire(0.0, cost=3)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # Nothing was consumed by the rejected trace.
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_backwards_acquire_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.acquire(1.0)
        with self.assertRaises(ValueError):
            limiter.acquire(0.5)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
