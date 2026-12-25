import math
import unittest

from repo_ready.rate_limit_sim_d25o3_075 import (
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.05).allowed)
        # 0.05s more brings the bucket back to exactly one token despite float rounding.
        self.assertTrue(bucket.request(0.1).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10)
        bucket.request(0.0, cost=9)
        denied = bucket.request(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(result.decisions[2].remaining, 0.0)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window (count 4) still overlaps by 75%: estimate 3.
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
        # Estimate is 4; one slot frees once the previous weight decays by 1/4.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(4.0)
        # 6s to the next window, then 5s for the carried count of 2 to decay to 1.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertAlmostEqual(limiter.request(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_on_bursty_trace(self) -> None:
        trace = bursty_trace(burst_size=4, bursts=3, interval_s=1.0)
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        self.assertEqual([d.allowed for d in result.decisions].count(True), 7)
        self.assertEqual(result.stats.total, 12)
        self.assertEqual(result.stats.allowed, 7)
        self.assertEqual(result.stats.denied, 5)
        self.assertAlmostEqual(result.stats.rejection_rate, 5 / 12)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        stats = simulate(TokenBucket(1.0, 1.0), []).stats
        self.assertEqual((stats.total, stats.denied, stats.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = bursty_trace(burst_size=5, bursts=4, interval_s=0.7, start=3.0)
        first = simulate(SlidingWindowCounter(3, 2.0), trace)
        second = simulate(SlidingWindowCounter(3, 2.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_must_follow_limiter_state(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [4.0])


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1.0), (math.inf, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_request_inputs(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (math.nan, math.inf, None):
                    with self.assertRaises(ValueError):
                        limiter.request(bad)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3)
                limiter.request(1.0)
                with self.assertRaises(ValueError):
                    limiter.request(0.5)

    def test_invalid_bursty_trace(self) -> None:
        with self.assertRaises(ValueError):
            bursty_trace(0, 1, 1.0)
        with self.assertRaises(ValueError):
            bursty_trace(1, 1, 0.0)


if __name__ == "__main__":
    unittest.main()
