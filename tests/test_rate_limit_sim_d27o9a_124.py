import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=5)
        simulate(bucket, [0.0] * 5)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(denied.retry_after_s).allowed)

    def test_partial_refill_shortens_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)

    def test_refill_precision_at_exact_interval(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        early = bucket.request(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001, places=9)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_sustained_rate_with_fractional_intervals(self) -> None:
        bucket = TokenBucket(rate_per_s=3, capacity=1)
        trace = [i / 3 for i in range(31)]
        result = simulate(bucket, trace)
        self.assertEqual(result.rejected_count, 0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining, 2.0)
        self.assertEqual(bucket.tokens, 2.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=4)
        self.assertTrue(bucket.request(0.0, cost=3).allowed)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60), [50.0] * 12)
        self.assertEqual(result.allowed_count, 10)
        self.assertEqual(result.rejected_count, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [50.0] * 10)
        denied = limiter.request(50.0)
        self.assertFalse(denied.allowed)
        # Next window starts in 10s; previous count 10 must decay to 9 (6s more).
        self.assertAlmostEqual(denied.retry_after_s, 16.0)
        self.assertFalse(limiter.request(65.9).allowed)
        self.assertTrue(limiter.request(66.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        simulate(limiter, [59.0] * 10)
        denied = limiter.request(60.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertTrue(limiter.request(60.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [0.0] * 10)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_gap_of_several_windows_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(simulate(limiter, [5.0, 5.0]).rejected_count, 0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed_count, 3)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.5, 1.5, 1.5, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.5, capacity=2), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1),
                               (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -1), (1, math.nan), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_non_monotonic_trace_rejected_without_state_change(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=2),
                        SlidingWindowCounter(limit=2, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 1.0, 0.5])
                self.assertIsNone(limiter.last_timestamp)
                self.assertEqual(simulate(limiter, [0.0, 0.0]).rejected_count, 0)

    def test_request_earlier_than_previous_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            limiter.request(4.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.5])

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
