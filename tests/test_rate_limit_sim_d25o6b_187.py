import math
import unittest

from repo_ready.rate_limit_sim_d25o6b_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2.0, capacity=3), [0.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0, 0.0, 0.0, 0.5, 0.5])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=5)
        for _ in range(5):
            self.assertTrue(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)
        denied = bucket.acquire(0.15)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.05)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 1.0)

    def test_retry_after_is_sufficient(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1 / 3 - 0.1)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)
        for capacity in (0, -2, 0.5, math.inf, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        for bad in (-1.0, math.nan, math.inf):
            with self.subTest(timestamp=bad), self.assertRaises(ValueError):
                bucket.acquire(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0, 12.5):
            self.assertTrue(limiter.acquire(t).allowed)
        denied = limiter.acquire(13.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.acquire(13.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.5)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit in (0, -1, 2.5, True, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(2.0)
        with self.assertRaises(ValueError):
            limiter.acquire(1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2), [0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))
        self.assertEqual(report.decisions, ())

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.01, 0.02, 0.5, 0.51, 1.7, 1.7, 1.71]
        first = simulate(TokenBucket(rate_per_s=2.5, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=2.5, capacity=2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
