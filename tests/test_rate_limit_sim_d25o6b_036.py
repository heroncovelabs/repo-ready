import math
import unittest

from repo_ready.rate_limit_sim_d25o6b_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        for _ in range(3):
            self.assertTrue(bucket.request(0.0).allowed)
        # 0.1 s steps accumulate float drift but each must refill one token.
        t = 0.0
        for _ in range(10):
            t += 0.1
            decision = bucket.request(t)
            self.assertTrue(decision.allowed, t)
            self.assertAlmostEqual(decision.remaining, 0.0)

    def test_partial_refill_reports_remaining(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.request(0.0, cost=4)
        decision = bucket.request(0.75)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=2)
        bucket.request(0.0)
        decision = bucket.request(60.0)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertFalse(bucket.request(0.49).allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.25, 1.0, 1.0, 1.0, 1.0, 3.5]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0, 1, 2, 3, 5])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.2)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.request(ts)
        denied = limiter.request(5.0)
        # Next window starts at 10; previous weight 4 * (1 - e/10) + 1 <= 4 at e = 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 7.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.request(ts)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertAlmostEqual(denied.remaining, 0.8)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.request(0.5)
        decision = limiter.request(1.5)
        # Estimate 10 * 0.5 + 0 = 5, so this request leaves 4 units.
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1),
                               (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -0.5), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=cost)

    def test_non_monotonic_requests_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.request(5.0)
            with self.assertRaises(ValueError):
                limiter.request(4.9)

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1).request(math.nan)
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [0.0, math.inf])

    def test_non_monotonic_trace_fails_before_mutating_state(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # No request from the rejected trace consumed a token.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
