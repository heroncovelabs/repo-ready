import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_160 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertTrue(bucket.acquire(0.1).allowed)
        # Refill never exceeds capacity.
        self.assertAlmostEqual(bucket.acquire(100.0).remaining, 1.0)

    def test_many_small_refills_accumulate(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.acquire(0.0)
        timestamps = [i / 30 for i in range(1, 11)]
        decisions = [bucket.acquire(t) for t in timestamps]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.acquire(1.0).allowed)
        denied = bucket.acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(1.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate in (0, -1.0, math.inf, math.nan, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)  # type: ignore[arg-type]
        for capacity in (0, -3, 1.5, True, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)  # type: ignore[arg-type]

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 3 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5 the previous window weighs 0.75 -> estimate 3.0.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(11.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * w + 0 + 1 <= 4 -> w <= 0.75 -> t >= 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        self.assertFalse(denied.allowed)
        # Wait 4s to the next window, then until 2 * w + 1 <= 2 -> w <= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit in (0, -1, 2.0, False):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -5, math.inf, math.nan, None):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)  # type: ignore[arg-type]


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])  # type: ignore[list-item]

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, False, False, True, False, True, True, False, False],
        )
        self.assertEqual(first.rejected, 5)
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
