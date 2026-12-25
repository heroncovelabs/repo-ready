import math
import unittest

from repo_ready.rate_limit_sim_d25o2_160 import (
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

    def test_refill_precision_with_float_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.2).allowed)
        # 0.3 - 0.2 is slightly below 0.1 in binary floating point.
        decision = bucket.acquire(0.3)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.acquire(0.0)
        decision = bucket.acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(1.0)
        bucket.acquire(1.0)
        denied = bucket.acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(1.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_denied_requests_do_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(0.0)
        bucket.acquire(0.5)
        self.assertTrue(bucket.acquire(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At 12.5 the previous window still weighs 0.75 * 4 = 3 requests.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        limiter.acquire(12.5)
        denied = limiter.acquire(13.0)
        # With one request in this window, 4 * (1 - f) + 1 + 1 <= 4 needs f = 0.5 -> 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.acquire(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        # Next window starts at 10; 2 * (1 - f) <= 1 needs f = 0.5 -> 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertTrue(limiter.acquire(5.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.nan, 1), (math.inf, 1), (1, 0), (1, 0.5), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-2, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in [math.nan, math.inf, "1.0", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_backwards_timestamp_rejected_by_limiter(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejection_rate), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
