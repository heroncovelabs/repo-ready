import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_float_drift(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        trace = [round(0.1 * i, 1) for i in range(11)]
        result = simulate(bucket, trace)
        self.assertTrue(all(d.allowed for d in result.decisions))
        self.assertEqual(result.rejected, 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.attempt(0.0)
        decision = bucket.attempt(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_partial_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.attempt(0.0)
        bucket.attempt(0.0)
        decision = bucket.attempt(0.125)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertTrue(bucket.attempt(0.25).allowed)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.attempt(0.0).allowed)
        denied = bucket.attempt(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertFalse(bucket.attempt(0.1 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(bucket.attempt(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).attempt(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.attempt(0.0, cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.attempt(5.0)
        with self.assertRaises(ValueError):
            bucket.attempt(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.attempt(5.0)
        # At t=12.5 the previous window still weighs 75%: 4 * 0.75 = 3 used.
        decision = limiter.attempt(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.attempt(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.attempt(5.0)
        denied = limiter.attempt(11.0)
        self.assertFalse(denied.allowed)
        # Needs the previous count of 4 to decay to 3 -> elapsed 2.5s, now 1.0s.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.attempt(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.attempt(2.0)
        limiter.attempt(2.0)
        denied = limiter.attempt(4.0)
        self.assertFalse(denied.allowed)
        # Wait 6s to the next window, then 5s for the count of 2 to decay to 1.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.attempt(14.9).allowed)
        self.assertTrue(limiter.attempt(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.attempt(0.0)
        decision = limiter.attempt(5.0)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).attempt(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_rejected_before_mutation(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_aggregate_stats_on_bursty_trace(self) -> None:
        trace = [0.0] * 4 + [1.0] * 4 + [10.0] * 2
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 5)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
