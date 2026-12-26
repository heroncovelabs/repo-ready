import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_175 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTest(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=5)
        for _ in range(5):
            bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost_and_partial_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=4)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 1.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_refill_is_fractional_and_capped(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2)
        self.assertEqual(bucket.request(0.0).remaining, 1.0)
        self.assertAlmostEqual(bucket.request(1.0).remaining, 0.5)
        self.assertEqual(bucket.request(100.0).remaining, 1.0)

    def test_refill_tolerates_accumulated_float_error(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t += 0.1
        self.assertLess(t, 1.0)
        self.assertTrue(bucket.request(t).allowed)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        bucket.request(0.0)
        bucket.request(0.5)
        self.assertTrue(bucket.request(1.0).allowed)


class SlidingWindowCounterTest(unittest.TestCase):
    def test_burst_up_to_limit_is_absorbed(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0, 1, 2, 3, 4])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual(result.decisions[3].remaining, 0.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0, 1, 2, 3):
            limiter.request(t)
        denied = limiter.request(4)
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(4 + denied.retry_after_s).allowed)

    def test_retry_after_waits_for_previous_window_to_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0, 1, 2, 3):
            limiter.request(t)
        self.assertTrue(limiter.request(12.5).allowed)
        denied = limiter.request(12.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_previous_window_weight_decays_linearly(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1)
        for _ in range(8):
            limiter.request(0.5)
        self.assertAlmostEqual(limiter.request(1.25).remaining, 3.0)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class SimulateTest(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.decisions[-1], Decision(2.0, True, 0.0, 1.0))

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.3, 0.7, 1.2, 1.2, 1.25, 3.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_before_mutating_limiter(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaisesRegex(ValueError, "precedes"):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)


class InvalidParametersTest(unittest.TestCase):
    def test_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)  # type: ignore[arg-type]

    def test_rejects_invalid_cost(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=2), SlidingWindowCounter(limit=2, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0)
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    limiter.request(0.0, cost=3)

    def test_rejects_decreasing_or_non_finite_timestamps(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=1), SlidingWindowCounter(limit=1, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)
                with self.assertRaises(ValueError):
                    limiter.request(math.nan)
                with self.assertRaises(ValueError):
                    limiter.request("6")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
