import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.05)
        decision = bucket.request(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1 - 0.3) / 3.0)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4)
        self.assertTrue(bucket.request(0.0, cost=3).allowed)
        denied = bucket.request(0.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)
        # From t=10 the previous 3 decay: 3 * (1 - x / 10) + 1 <= 3 at x = 10/3.
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 10.0 + 10.0 / 3 - 1.0)
        self.assertEqual(result.max_retry_after_s, result.decisions[3].retry_after_s)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        denied = limiter.request(12.5)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - x / 10) + 1 + 1 <= 4, i.e. x >= 5 -> t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(4.0)
        # Next window starts at 10 with previous=2; needs 2 * (1 - x/10) + 1 <= 2.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(10.0).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_clears_history(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window_s in [(0, 1), (1, 0), (-3, 1), (1, math.inf)]:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_non_monotonic_trace_rejected_before_mutation(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_backwards_request_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)

    def test_invalid_timestamps_and_costs(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for bad in (math.nan, math.inf, None, "0"):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    bucket.request(bad)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
