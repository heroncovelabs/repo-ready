import math
import unittest

from repo_ready.rate_limit_sim_d25o3_160 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1)
        self.assertTrue(bucket.request(0.0).allowed)
        # Ten 1-second steps accumulate 0.1 tokens each with float rounding.
        for step in range(1, 10):
            self.assertFalse(bucket.request(float(step)).allowed)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.375)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(limiter.request(0.0).allowed)
        # At t=12.5 the previous window still weighs 75%: 4 * 0.75 = 3 used.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; weight of 2 must decay to 1 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_stale_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, (1.0, 2.0), 3.0]
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, False, True])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 5.0, 5.0, 5.05]
        first = simulate(SlidingWindowCounter(3, 1), trace)
        second = simulate(SlidingWindowCounter(3, 1), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        stats = simulate(TokenBucket(1, 1), []).stats
        self.assertEqual((stats.total, stats.rejected, stats.rejection_rate), (0, 0, 0.0))


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5), (math.inf, 1), (1, math.nan), (True, 1), ("1", 1)]:
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-2, 1), (1, -1), (1, math.inf)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace(self) -> None:
        for limiter in (TokenBucket(5, 1), SlidingWindowCounter(5, 1)):
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                simulate(limiter, [0.0, 2.0, 1.0])

    def test_non_monotonic_direct_requests(self) -> None:
        for limiter in (TokenBucket(5, 1), SlidingWindowCounter(5, 1)):
            limiter.request(2.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(1.0)

    def test_invalid_timestamps_and_costs(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            for item in [math.nan, math.inf, "0", (0.0, 0.0), (0.0, -1.0), (0.0, 3.0), (0.0, 1.0, 2.0)]:
                with self.subTest(limiter=type(limiter).__name__, item=item), self.assertRaises(ValueError):
                    simulate(limiter, [item])


if __name__ == "__main__":
    unittest.main()
