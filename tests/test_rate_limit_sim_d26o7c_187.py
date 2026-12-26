import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_187 import (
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

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        denied = bucket.request(0.05)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        allowed = bucket.request(0.1)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_is_exact_and_admitted(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1.0 - 0.3) / 3.0)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0).request(0.0, cost=3.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 75%: estimate 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Need previous weight <= 3/4, i.e. 2.5 s into the new window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(4.0)
        # 6 s to the boundary, then 5 s until the weight of 2 drops to 1.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.0).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_direct_request_going_backwards_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(3.0)
        with self.assertRaises(ValueError):
            bucket.request(2.9)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for bad in [math.nan, math.inf, "1.0", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
