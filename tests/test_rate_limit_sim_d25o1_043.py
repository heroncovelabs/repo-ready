import math
import unittest

from repo_ready.rate_limit_sim_d25o1_043 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTest(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=3), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=1)
        bucket.request(0.0)
        decision = bucket.request(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.2)
        self.assertAlmostEqual(decision.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + decision.retry_after_s).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.3)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=5, capacity=2)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 1.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=5)
        self.assertEqual(bucket.request(0.0, cost=4), Decision(0.0, True, 0.0, 1.0))
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class SlidingWindowCounterTest(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0, 0, 1, 1, 1])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual(result.decisions[3].remaining, 0.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        decision = limiter.request(1.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 11.5)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(9.0)
        decision = limiter.request(12.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.8)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        self.assertAlmostEqual(limiter.request(15.0).remaining, 1.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class SimulateTest(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0, 0, 0, 0, 2])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual((result.total, result.rejection_rate), (0, 0.0))

    def test_is_deterministic(self) -> None:
        trace = [0, 0.1, 0.1, 0.5, 2.0, 2.0, 2.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


class InvalidParametersTest(unittest.TestCase):
    def test_non_positive_rate_and_capacity(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_non_positive_limit_and_window(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.5), (True, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_numeric_parameter(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1", capacity=1)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_timestamp_before_previous_request(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            limiter.request(4.0)

    def test_timestamp_before_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=1, start_s=10.0).request(9.0)

    def test_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
