import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        # Ten 0.01 s steps accumulate binary rounding error but must still refill one token.
        decisions = [bucket.request(round(0.01 * i, 2)) for i in range(1, 11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])
        self.assertAlmostEqual(decisions[4].remaining, 0.5)

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_matches_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_denied_requests_consume_nothing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(0.0)
        for _ in range(5):
            self.assertFalse(bucket.request(0.5).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        self.assertTrue(bucket.request(0.0, cost=3.0).allowed)
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3, leaving room for one.
        first = limiter.request(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # 4 * (1 - f) + 1 <= 4  =>  f >= 0.25  =>  t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(3.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - f) + 1 <= 2 => f >= 0.5 => t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_retry_after_for_full_cost_waits_for_clean_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(9.0, cost=2.0)
        denied = limiter.request(9.5, cost=2.0)
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertTrue(limiter.request(20.0, cost=2.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertTrue(limiter.request(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1.0), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_rejects_decreasing_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [1.0, 0.5])


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (1, math.nan), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_request_inputs(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(math.nan)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3.0)
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)


if __name__ == "__main__":
    unittest.main()
