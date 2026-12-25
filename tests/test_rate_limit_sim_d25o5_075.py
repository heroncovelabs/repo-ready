import math
import unittest

from repo_ready.rate_limit_sim_d25o5_075 import (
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

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=10)
        for _ in range(10):
            self.assertTrue(bucket.acquire(0.0).allowed)
        # 0.1 s of refill per step, in floats that do not sum exactly.
        t = 0.0
        for _ in range(100):
            t += 0.1
            self.assertTrue(bucket.acquire(t).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0, places=6)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_and_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        bucket.acquire(0.1)  # 0.4 tokens refilled -> still denied
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.5).allowed)
        self.assertTrue(bucket.acquire(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=15 half of the previous window overlaps: estimate = 4 * 0.5 = 2.
        first = limiter.acquire(15.0)
        second = limiter.acquire(15.0)
        third = limiter.acquire(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(second.allowed)
        self.assertAlmostEqual(second.remaining, 0.0)
        self.assertFalse(third.allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(11.0)  # estimate = 4 * 0.9 = 3.6
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 1 <= 4 -> f = 0.25 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(2.0)
        limiter.acquire(2.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * (1 - f) + 1 <= 2 -> f = 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, [])
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1.0, window_s=bad)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        for bad in (0, -1.0, 3.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=bad)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)


if __name__ == "__main__":
    unittest.main()
