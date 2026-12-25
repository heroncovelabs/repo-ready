import math
import unittest

from repo_ready.rate_limit_sim_d25o4_160 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.check(0.0).allowed)
        denied = bucket.check(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.check(0.2 + denied.retry_after_s).allowed)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.check(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.check(float(step)).allowed)
        self.assertTrue(bucket.check(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.check(0.0)
        self.assertEqual(bucket.check(1000.0).remaining, 2.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (1, 0.5),
                               (math.nan, 1), (math.inf, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.check(5.0)
        with self.assertRaises(ValueError):
            bucket.check(4.0)
        with self.assertRaises(ValueError):
            bucket.check(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(0.0)
        denied = limiter.check(1.0)
        self.assertAlmostEqual(denied.retry_after_s, 11.5)
        self.assertFalse(limiter.check(12.4).allowed)
        self.assertTrue(limiter.check(12.5).allowed)

    def test_retry_after_within_window_as_previous_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(5.0)
        denied = limiter.check(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.check(12.5).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.check(0.0)
        limiter.check(0.0)
        self.assertEqual(limiter.check(2.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0),
                              (1, 0.0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), [0.0, 0.0, 0.0, 0.5, 1.0])
        stats = result.stats
        self.assertEqual((stats.total, stats.allowed, stats.denied), (5, 3, 2))
        self.assertAlmostEqual(stats.rejection_rate, 0.4)
        self.assertAlmostEqual(stats.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        stats = simulate(TokenBucket(1.0, 1), []).stats
        self.assertEqual((stats.total, stats.rejection_rate, stats.max_retry_after_s), (0, 0.0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Limiter state is untouched, so the full bucket still admits at t=0.
        self.assertTrue(bucket.check(0.0).allowed)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 1.3, 1.3, 1.3, 2.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
