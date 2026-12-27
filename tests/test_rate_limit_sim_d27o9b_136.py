import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_136 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=3, refill_rate_per_s=2), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_retry_after_is_time_to_one_token(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=2)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertEqual(bucket.acquire(0.0), Decision(0.0, False, 0.5, 0.0))
        denied = bucket.acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.acquire(0.25 + denied.retry_after_s).allowed)

    def test_refill_precision_over_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.acquire(step / 10).allowed)
        self.assertTrue(bucket.acquire(1.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 1.0)

    def test_fractional_rate_refill(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=3)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.3).allowed)
        self.assertTrue(bucket.acquire(1 / 3).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        denied = simulate(limiter, [0.0] * 5).decisions[-1]
        self.assertAlmostEqual(denied.retry_after_s, 12.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        result = simulate(limiter, [0.0, 0.0, 0.0, 10.0, 10.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        denied = result.decisions[-1]
        self.assertAlmostEqual(denied.retry_after_s, 10 / 3)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [0.0] * 4)
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        cases = [(0, 1), (-1, 1), (0.5, 1), (1, 0), (1, -2), (1, math.inf), (math.nan, 1), (True, 1), ("3", 1)]
        for capacity, rate in cases:
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1.5, 1), (True, 1), (1, 0), (1, -1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 2.0, 1.0])
                self.assertIsNone(limiter.last_timestamp)

    def test_trace_before_limiter_history_rejected(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [4.0])
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in [-1.0, math.nan, math.inf, "1", None, False]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), [0.0, bad])  # type: ignore[list-item]

    def test_equal_timestamps_allowed_and_empty_trace(self) -> None:
        self.assertEqual(simulate(TokenBucket(2, 1), [1.0, 1.0]).rejected, 0)
        empty = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual((empty.total, empty.rejection_rate), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
