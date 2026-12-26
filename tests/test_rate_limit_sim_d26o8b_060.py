import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_060 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.2 + denied.retry_after_s).allowed)

    def test_retry_after_honours_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=4)
        bucket.acquire(0.0, cost=4)
        denied = bucket.acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=10)
        simulate(bucket, [0.0] * 10)
        decision = None
        for step in range(1, 101):
            decision = bucket.acquire(step * 0.1, cost=0.01)
        assert decision is not None
        # 10 s at 0.1 tokens/s refills 1 token; 100 requests cost 1 token.
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_does_not_consume_on_deny(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(0.0)
        bucket.acquire(0.5)
        self.assertTrue(bucket.acquire(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [0.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [0.0] * 10)
        denied = limiter.acquire(0.0)
        self.assertFalse(denied.allowed)
        # At t=11 the previous window weighs 0.9 * 10 = 9, leaving room for one.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(10.9).allowed)
        self.assertTrue(limiter.acquire(11.0).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [5.0] * 4)
        denied = limiter.acquire(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.8)
        # Need 4 * (1 - e / 10) <= 3, i.e. e >= 2.5, so wait 0.5 s.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_rejects_non_positive_parameters(self) -> None:
        for bad in (0, -1.0, math.inf, math.nan, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for bad in (0, -1, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=bad)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).acquire(0.0, cost=3)

    def test_rejects_non_monotonic_trace_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_rejects_time_going_backwards_across_calls(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_rejects_non_finite_timestamps(self) -> None:
        for bad in (math.nan, math.inf, None, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
