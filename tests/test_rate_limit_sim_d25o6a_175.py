import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        self.assertAlmostEqual(bucket.request(0.0).retry_after_s, 10.0)
        denied = bucket.request(9.99)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.01, places=9)
        allowed = bucket.request(10.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_accounts_for_cost_and_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=4, initial_tokens=0.5)
        decision = bucket.request(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5 / 4.0)
        self.assertEqual(decision.remaining, 0.5)
        self.assertTrue(bucket.request(decision.retry_after_s, cost=2.0).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [0.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)

    def test_retry_after_waits_for_previous_window_to_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(0.0)
        denied = limiter.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(10.9).allowed)
        self.assertTrue(limiter.request(11.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(5):
            limiter.request(5.0)
        for _ in range(5):
            self.assertTrue(limiter.request(10.0).allowed)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(12.0).allowed)

    def test_weighted_previous_window_estimate(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(9.0)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True, False])
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(5, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.25, 0.7, 1.3, 1.3, 2.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_initial_tokens(self) -> None:
        for bad in (-0.1, 2.0, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, 1.0, initial_tokens=bad)

    def test_rejects_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0).request(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=0)

    def test_rejects_backwards_timestamp(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)

    def test_non_monotonic_trace_fails_closed_without_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_rejects_non_finite_trace_timestamps(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(2, 1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
