import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_150 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self):
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        result = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.allowed, 5)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_remaining_tokens_reported(self):
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0])

    def test_refill_precision(self):
        bucket = TokenBucket(rate=2.0, capacity=10.0, initial=0.0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        d = bucket.acquire(0.5)  # 1.0 token refilled
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)
        self.assertAlmostEqual(bucket.acquire(1.25).remaining, 0.5)

    def test_refill_capped_at_capacity(self):
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        d = bucket.acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after_computation(self):
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        d = bucket.acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 0.25)
        self.assertEqual(d.remaining, 0.0)
        # waiting exactly retry_after_s makes the next request pass
        self.assertTrue(bucket.acquire(0.25).allowed)

    def test_retry_after_with_partial_tokens_and_cost(self):
        bucket = TokenBucket(rate=2.0, capacity=4.0, initial=1.0)
        d = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.0)

    def test_allowed_has_zero_retry_after(self):
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        d = bucket.acquire(0.0)
        self.assertIsInstance(d, Decision)
        self.assertTrue(d.allowed)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_tokens_property(self):
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.tokens, 2.0)

    def test_non_monotonic_timestamp_rejected(self):
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)

    def test_simulate_rejects_non_monotonic_trace(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [0.0, 2.0, 1.0])

    def test_invalid_parameters(self):
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)
        for capacity in (0, -2.0, math.nan, math.inf, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)
        for initial in (-1.0, 3.0, math.nan):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=2.0, initial=initial)

    def test_invalid_request_inputs(self):
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for t in (math.nan, math.inf, None, True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                bucket.acquire(t)
        for cost in (0.0, -1.0, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost=cost)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3.0)  # can never be served


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self):
        limiter = SlidingWindowCounter(limit=3, window_s=10.0)
        result = simulate(limiter, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_window_slides(self):
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(limiter, [0.0, 5.0, 9.0, 10.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, True])

    def test_retry_after_computation(self):
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(0.0)
        limiter.acquire(4.0)
        d = limiter.acquire(6.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 4.0)  # oldest (0.0) expires at 10.0
        self.assertTrue(limiter.acquire(10.0).allowed)

    def test_burst_then_recovery(self):
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        result = simulate(limiter, [0.0] * 6 + [1.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)

    def test_invalid_parameters(self):
        for limit in (0, -1, 1.5, True, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamp_rejected(self):
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.acquire(2.0)
        with self.assertRaises(ValueError):
            limiter.acquire(math.nan)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self):
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_aggregate_stats(self):
        result = simulate(SlidingWindowCounter(limit=1, window_s=5.0), [0.0, 1.0, 2.0, 6.0])
        self.assertEqual(result.total, 4)
        self.assertEqual(result.allowed, 2)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.5)

    def test_unsupported_limiter(self):
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])


if __name__ == "__main__":
    unittest.main()
