import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_010 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        # Ten 1-second steps of 0.1 tokens accumulate float error but must
        # still amount to exactly one token.
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).request(0.0)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.request(5.0).allowed)
        # At t=12.5 the previous window still overlaps 75%: estimate 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        limiter.request(12.5)
        denied = limiter.request(13.0)
        self.assertFalse(denied.allowed)
        # Needs previous weight <= 2/4, i.e. 50% into the window at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(1.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at t=10 with previous=2; needs weight <= 1/2.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_retry_after_when_cost_equals_limit(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(3.0, cost=2)
        denied = limiter.request(4.0, cost=2)
        self.assertAlmostEqual(denied.retry_after_s, 16.0)
        self.assertTrue(limiter.request(20.0, cost=2).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.inf), (math.nan, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        for cost in (0, -1, 2.5):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                limiter.request(0.0, cost=cost)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was applied, so the bucket is still full.
        self.assertEqual(bucket.tokens, 1.0)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.inf])

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.request(10.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [5.0, 6.0])

    def test_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0], cost=0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, False, False, True, False, True, True, False, False],
        )
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
