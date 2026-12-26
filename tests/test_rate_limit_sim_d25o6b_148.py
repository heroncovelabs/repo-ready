import math
import unittest

from repo_ready.rate_limit_sim_d25o6b_148 import (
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

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.25, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertFalse(bucket.request(0.25 + denied.retry_after_s - 0.01, cost=2).allowed)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_request_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(ts).allowed)
        # At t=15 the previous window still contributes 4 * 0.5 = 2 units.
        first = limiter.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        self.assertTrue(limiter.request(16.0, cost=2).allowed)
        denied = limiter.request(16.0)
        # Estimate is 2 + 4 * 0.4 = 3.6; need 2 + 4 * (1 - e/10) <= 3 -> e >= 7.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.request(17.4).allowed)
        self.assertTrue(limiter.request(16.0 + denied.retry_after_s).allowed)

    def test_retry_after_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        # Next window starts at 10; need 2 * (1 - e/10) <= 1 -> e >= 5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_window_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (1, 0.0), (1, -1.0), (1, math.nan), ("5", 1.0)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 5), [0.0, 2.0, 1.0])

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(5, 1.0), [0.0, math.inf])

    def test_malformed_pair_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 5), [(0.0, 1.0, 2.0)])

    def test_weighted_trace_and_stats(self) -> None:
        trace = [(0.0, 3), (0.0, 2), (0.5, 1), (2.0, 2)]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=4), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[2].remaining, 0.5)
        self.assertAlmostEqual(result.decisions[3].remaining, 0.0)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.rejected, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 1.5, 1.5, 3.0]
        self.assertEqual(
            simulate(TokenBucket(2.0, 2), trace), simulate(TokenBucket(2.0, 2), trace)
        )


if __name__ == "__main__":
    unittest.main()
