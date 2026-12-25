import math
import unittest

from repo_ready.rate_limit_sim_d25o1_180 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_matches_token_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.5, 1.5, 1.5, 1.5]
        first = simulate(TokenBucket(2.0, 2), trace)
        second = simulate(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)
        self.assertEqual(first.max_retry_after_s, max(d.retry_after_s for d in first.decisions))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 the previous window weighs 0.5: estimate 2.0.
        self.assertAlmostEqual(limiter.request(15.0).remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - x / 10) + 1 <= 4, so x = 2.5 -> t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(1.0)
        denied = limiter.request(2.0)
        # Next window starts at 10; need 2 * (1 - x / 10) + 1 <= 2, so x = 5.
        self.assertAlmostEqual(denied.retry_after_s, 13.0)
        self.assertTrue(limiter.request(2.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        cases = [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]
        for rate, capacity in cases:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=limiter, cost=cost), self.assertRaises(ValueError):
                    limiter.request(0.0, cost)

    def test_non_monotonic_request_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=limiter), self.assertRaises(ValueError):
                limiter.request(4.999)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
