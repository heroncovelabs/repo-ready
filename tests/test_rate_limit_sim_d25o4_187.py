import math
import unittest

from repo_ready.rate_limit_sim_d25o4_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 1.0).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_and_sufficient(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=2)
        self.assertEqual(denied.retry_after_s, 2.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.5, 0.5, 1.7, 3.0]
        first = simulate(TokenBucket(rate=1.5, capacity=2), trace)
        second = simulate(TokenBucket(rate=1.5, capacity=2), trace)
        self.assertEqual(first, second)
        self.assertEqual(first.max_retry_after_s, max(d.retry_after_s for d in first.decisions))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.denied, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5, 75% of the previous window still overlaps: 4 * 0.75 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        limiter.request(12.5)
        denied = limiter.request(12.5)
        # Needs previous weight 4 * (1 - e/10) <= 2, i.e. e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        # Wait 6s to reach t=10, then 2 * (1 - e/10) <= 1 needs e >= 5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.0).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(rate=1, capacity=2), SlidingWindowCounter(limit=2, window_s=1)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.request(0.0, cost=cost)

    def test_non_monotonic_request_rejected(self) -> None:
        for limiter in (TokenBucket(rate=1, capacity=2), SlidingWindowCounter(limit=2, window_s=1)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(4.0)

    def test_non_monotonic_trace_fails_before_mutating_state(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, None, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1, capacity=1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
