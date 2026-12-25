import math
import unittest

from repo_ready.rate_limit_sim_d25o3_200 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5)
        decisions = [bucket.allow(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(decisions[5].retry_after_s, 0.5)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=10)
        for _ in range(10):
            bucket.allow(0.0)
        decision = bucket.allow(0.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_slow_refill_boundary(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        early = bucket.allow(9.99)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.01)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=2)
        bucket.allow(0.0, cost=2)
        denied = bucket.allow(1.7, cost=1.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1.5 - 1.7 * 0.3) / 0.3)
        self.assertTrue(bucket.allow(1.7 + denied.retry_after_s, cost=1.5).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1, 1),
            (1, 0),
            (1, -2),
            (math.nan, 1),
            (1, math.inf),
            (True, 1),
            ("1", 1),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        decisions = [limiter.allow(10.0) for _ in range(11)]
        self.assertEqual([d.allowed for d in decisions], [True] * 10 + [False])
        self.assertEqual(decisions[9].remaining, 0.0)
        # Next window starts at 60; previous weight must decay to 0.9 so 9 + 1 fits.
        self.assertAlmostEqual(decisions[10].retry_after_s, 56.0)
        self.assertFalse(limiter.allow(65.9).allowed)
        self.assertTrue(limiter.allow(66.0).allowed)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.allow(5.0)
        first = limiter.allow(12.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.allow(12.0).allowed)
        denied = limiter.allow(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.allow(12.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.allow(0.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-5, 1), (1, -0.5), (math.inf, 1), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_timestamp(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1)
        limiter.allow(2.0)
        with self.assertRaises(ValueError):
            limiter.allow(1.5)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 7 + [1.0] * 3
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), trace)
        self.assertEqual(result.total, 10)
        self.assertEqual(result.allowed, 7)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.3)
        self.assertEqual(result.max_retry_after_s, 0.5)
        self.assertEqual([d.timestamp for d in result.decisions], trace)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.25, 0.25, 0.9, 1.4, 2.0, 2.0, 2.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # No quota was consumed by the rejected trace.
        self.assertEqual(bucket.allow(0.0).remaining, 1.0)

    def test_trace_before_last_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.allow(3.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [2.0])
        with self.assertRaises(ValueError):
            simulate(limiter, [3.0, math.inf])


if __name__ == "__main__":
    unittest.main()
