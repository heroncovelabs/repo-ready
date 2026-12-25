import math
import unittest

from repo_ready.rate_limit_sim_d25o4_100 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4, 3, 2, 1, 0, 0, 0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=2, initial_tokens=0.5)
        denied = bucket.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertFalse(bucket.request(1.1).allowed)
        allowed = bucket.request(1.125)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_precision_tolerates_float_error(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1, initial_tokens=0)
        self.assertFalse(bucket.request(0.2).allowed)
        # (0.3 - 0.2) * 10 is 0.9999999999999998 in binary floating point.
        self.assertTrue(bucket.request(0.3).allowed)

    def test_refill_accumulates_over_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1, initial_tokens=0)
        timestamps = [i * 0.01 for i in range(11)]
        result = simulate(bucket, timestamps)
        self.assertEqual([d.allowed for d in result.decisions], [False] * 10 + [True])

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        self.assertTrue(bucket.request(0.0, cost=2).allowed)
        denied = bucket.request(0.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3, 2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_across_window_boundary(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        decisions = simulate(limiter, [0.0] * 5).decisions
        self.assertAlmostEqual(decisions[-1].retry_after_s, 12.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_window_as_previous_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [0.0] * 4)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_previous_window_weight_reduces_remaining(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1)
        simulate(limiter, [0.5] * 4)
        decision = limiter.request(1.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 4 * 0.75 - 1)

    def test_long_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.1, 0.1, 0.7, 1.3, 1.3, 2.0]
        first = simulate(SlidingWindowCounter(3, 1), trace)
        second = simulate(SlidingWindowCounter(3, 1), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        for initial in (-0.1, 1.5, math.nan):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1, 1, initial_tokens=initial)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -1), (math.inf, 1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.request(0.0, cost=cost)

    def test_non_monotonic_trace_fails_without_state_change(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)

    def test_trace_before_last_seen_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0, 6.0])
        with self.assertRaises(ValueError):
            limiter.request(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
