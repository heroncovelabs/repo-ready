import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_float_drift(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.allow(0.2).allowed)
        # 0.3 - 0.2 is slightly below 0.1 in binary floating point.
        decision = bucket.allow(0.3)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        # A long idle period never overfills the bucket.
        self.assertAlmostEqual(bucket.allow(100.0).remaining, 1.0)

    def test_retry_after_is_exact_wait_for_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.allow(0.0 + denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.allow(0.0, cost=3)
        denied = bucket.allow(1.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.allow(2.0, cost=2).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window_is_capped(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.allow(0.0)
        # At t=1.5 the previous window contributes 10 * 0.5 = 5.
        decision = limiter.allow(1.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_retry_after_waits_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.allow(0.0)
        denied = limiter.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.1)
        self.assertFalse(limiter.allow(1.05).allowed)
        self.assertTrue(limiter.allow(denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=2.0)
        for _ in range(4):
            limiter.allow(1.0)
        limiter.allow(2.0)  # rolls into window 1; estimate 4 -> denied
        denied = limiter.allow(2.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/2) + 0 + 1 <= 4  ->  e >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.allow(2.5).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_deterministic_for_identical_traces(self) -> None:
        trace = [0.0, 0.0, 0.05, (0.1, 2.0), 0.4, 0.4, 1.3]
        first = simulate(TokenBucket(rate_per_s=3.0, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=3.0, capacity=3), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_sliding_window_rejects_non_positive_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -0.5), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_monotonic_trace_fails_before_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # The bucket is untouched, so the first request is still allowed.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_limiter_rejects_backwards_timestamp(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.allow(2.0)
        with self.assertRaises(ValueError):
            limiter.allow(1.9)

    def test_invalid_trace_entries(self) -> None:
        for trace in [[math.nan], [math.inf], [(0.0, 0.0)], [(0.0, -1.0)], [(0.0,)], ["0"]]:
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(rate_per_s=1.0, capacity=1), trace)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2).allow(0.0, cost=3)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).allow(0.0, cost=3)


if __name__ == "__main__":
    unittest.main()
