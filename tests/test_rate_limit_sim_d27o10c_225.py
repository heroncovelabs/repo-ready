import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_225 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 100):
            self.assertFalse(bucket.request(step * 0.1).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_reflects_token_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(0.125)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + decision.retry_after_s).allowed)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10)
        self.assertTrue(bucket.request(0.0, cost=7).allowed)
        decision = bucket.request(0.0, cost=5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 2.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)

    def test_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        # At t=15 half of the previous window overlaps: estimate is 5.
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(9.0)
        decision = limiter.request(10.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)
        self.assertTrue(limiter.request(10.0 + decision.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(2.0)
        decision = limiter.request(2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 9.0)
        self.assertFalse(limiter.request(10.5).allowed)
        self.assertTrue(limiter.request(11.0).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (1, math.inf), (1, "1")]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 4 + [2.0] * 4
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, True, False, False],
        )
        self.assertEqual((result.allowed, result.denied), (5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 1.7, 1.7, 1.7, 3.2]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
