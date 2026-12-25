import math
import unittest

from repo_ready.rate_limit_sim_d25o4_200 import (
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
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.05).allowed)
        decision = bucket.try_acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        later = bucket.try_acquire(0.125)
        self.assertFalse(later.allowed)
        self.assertAlmostEqual(later.remaining, 0.25)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.try_acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.try_acquire(0.0, cost=4)
        denied = bucket.try_acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(bucket.try_acquire(1.5, cost=3).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(0.0, cost=cost)

    def test_backwards_timestamp_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        self.assertEqual(bucket.try_acquire(5.0).remaining, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(9.0)
        # 25% into the next window: estimate = 4 * 0.75 = 3.
        decision = limiter.try_acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(9.0)
        denied = limiter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) <= 3, i.e. f >= 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(4.0)
        limiter.try_acquire(4.0)
        denied = limiter.try_acquire(6.0)
        # Next window starts at 10; need 2 * (1 - f) <= 1, i.e. f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.try_acquire(14.9).allowed)
        self.assertTrue(limiter.try_acquire(15.0).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(0.5)
        decision = limiter.try_acquire(2.9)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -1.0), (1, math.nan), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).try_acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 3.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual(result.total, 8)
        self.assertEqual(result.rejected, 4)
        self.assertEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual([d.timestamp for d in result.decisions], trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # No request was applied, so the bucket is still full.
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_invalid_timestamps(self) -> None:
        for trace in ([math.nan], [0.0, math.inf], ["1"], [True]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), trace)


if __name__ == "__main__":
    unittest.main()
