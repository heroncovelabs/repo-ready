import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        for step in range(1, 101):
            decision = bucket.acquire(step * 0.1)
            self.assertTrue(decision.allowed, step)
            self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0, cost=3)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=4)
        bucket.acquire(0.0, cost=4)
        denied = bucket.acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(bucket.acquire(5.9, cost=3).allowed)
        self.assertTrue(bucket.acquire(6.0, cost=3).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5, 75% of the previous window overlaps: weighted count is 3.
        allowed = limiter.acquire(12.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(1.0)
        limiter.acquire(2.0)
        denied = limiter.acquire(3.0)
        # Next window starts at 10; previous count 2 must decay to 1 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(3.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.5)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, (1.0, 2.0), 4.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, True],
        )
        self.assertEqual(result.total, 7)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)
        self.assertEqual(result.decisions[5].cost, 2.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_rejected_before_applying(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_trace_entries(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        for trace in ([-1.0], [math.nan], [math.inf], ["1"], [True], [(1.0,)], [(1.0, 0.0)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(bucket, trace)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_parameters(self) -> None:
        for rate, capacity in ((0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_sliding_window_parameters(self) -> None:
        for limit, window in ((0, 1), (1, 0), (-1, 1), (1, -1), (1, math.inf), ("3", 1)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_cost_validation(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=cost)

    def test_backwards_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.acquire(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.acquire(4.0)


if __name__ == "__main__":
    unittest.main()
