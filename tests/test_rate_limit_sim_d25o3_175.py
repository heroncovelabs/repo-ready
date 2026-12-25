import math
import unittest

from repo_ready.rate_limit_sim_d25o3_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1)
        self.assertTrue(bucket.check(0.0).allowed)
        # Ten 1-second steps of 0.1 tokens must add up to one whole token.
        for step in range(1, 10):
            self.assertFalse(bucket.check(float(step)).allowed)
        decision = bucket.check(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.check(0.0, cost=3)
        self.assertEqual(bucket.check(100.0).remaining, 2.0)

    def test_retry_after_matches_token_deficit(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.check(0.0, cost=2)
        denied = bucket.check(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_sustained_rate_after_burst(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0]
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, True],
        )
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_cost_and_timestamps(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.check(math.nan)
        bucket.check(5.0)
        with self.assertRaises(ValueError):
            bucket.check(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.check(5.0)
        # At t=12.5 the previous window still weighs 0.75 -> estimate 3.
        decision = limiter.check(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.check(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.check(5.0)
        denied = limiter.check(10.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * (1 - x/10) <= 3 once x >= 2.5 seconds into the window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.check(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.check(1.0)
        limiter.check(1.0)
        denied = limiter.check(4.0)
        self.assertFalse(denied.allowed)
        # Wait 6 s to the next window, then 5 s for 2 * (1 - x/10) <= 1.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.check(14.9).allowed)
        self.assertTrue(limiter.check(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.check(0.0, cost=2)
        self.assertEqual(limiter.check(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1), (1, math.inf), ("5", 1)]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        with self.assertRaises(ValueError):
            limiter.check(0.0, cost=5)
        limiter.check(3.0)
        with self.assertRaises(ValueError):
            limiter.check(2.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.denied, result.rejection_rate), (0, 0, 0.0))

    def test_weighted_trace_items(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [(0.0, 3), (0.0, 3), (1.0, 3)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens up front, so the bucket was never drained.
        self.assertTrue(bucket.check(0.0).allowed)

    def test_invalid_trace_items(self) -> None:
        for trace in ([math.inf], [(0.0, -1)], [(0.0, 1, 2)], ["soon"]):
            with self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(2, 1), trace)


if __name__ == "__main__":
    unittest.main()
