import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_048 import (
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

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        # 0.1 s at 10 tokens/s refills exactly one token despite float rounding.
        timestamps = [round(0.1 * i, 10) for i in range(1, 101)]
        result = simulate(bucket, timestamps)
        self.assertEqual(result.rejected, 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_partial_refill_reports_fractional_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(0.125)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.125)

    def test_retry_after_is_honoured(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        bucket.request(10.0)
        denied = bucket.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(bucket.request(10.5 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.request(0.0, cost=4)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_invalid_parameters(self) -> None:
        invalid = [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]
        for rate, capacity in invalid:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0, 1.0, 2.0, 3.0])
        # At t=15 the previous window weighs 50%: estimate 2, so two more fit.
        result = simulate(limiter, [15.0, 15.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.decisions[0].remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0, 1.0, 2.0, 3.0])
        simulate(limiter, [15.0, 15.0])
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        # Estimate 4*(1-f)+2 <= 3 needs f >= 0.75, i.e. t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [4.0, 4.0])
        denied = limiter.request(6.0)
        self.assertFalse(denied.allowed)
        # Next window: 2*(1-f) + 1 <= 2 needs f >= 0.5, i.e. t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertFalse(limiter.request(0.5).allowed)
        self.assertTrue(limiter.request(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (1, 0.0), (1, -1.0), (1, math.inf), (None, 1.0)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_touching_limiter(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_aggregate_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, 0.25, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 0.75)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.3, 0.3, 0.9, 1.7, 1.7, 1.7]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
