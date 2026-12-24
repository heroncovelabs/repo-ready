import math
import unittest

from repo_ready.rate_limit_sim_d24a6_154 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=3)
        simulate(bucket, [0.0, 0.0, 0.0])
        partial = bucket.acquire(0.25)
        self.assertFalse(partial.allowed)
        self.assertTrue(math.isclose(partial.remaining, 0.75))
        # One token accrues after exactly 1/3 s despite float rounding.
        refilled = bucket.acquire(1 / 3)
        self.assertTrue(refilled.allowed)
        self.assertAlmostEqual(refilled.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 1.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0, cost=2)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.acquire(0.0, cost=4)
        self.assertAlmostEqual(bucket.acquire(0.0, cost=3).retry_after_s, 1.5)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 1.0, 1.0, 1.0, 1.0]
        first = simulate(TokenBucket(5.0, 3), trace)
        second = simulate(TokenBucket(5.0, 3), trace)
        self.assertEqual(first, second)
        self.assertEqual(first.max_retry_after_s, max(d.retry_after_s for d in first.decisions))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [1.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:4]], [3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.denied, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # Halfway into the next window the previous count weighs 4 * 0.5 = 2.
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_crosses_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(2.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [9.0] * 4)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_limiter_parameters(self) -> None:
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

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.acquire(0.0, cost=0)
                with self.assertRaises(ValueError):
                    limiter.acquire(0.0, cost=3)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 1.0, 0.5])
                self.assertEqual(simulate(limiter, [0.0, 0.0]).allowed, 2)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), [0.0, bad])

    def test_acquire_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)
                with self.assertRaises(ValueError):
                    simulate(limiter, [3.0])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
