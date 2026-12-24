import math
import unittest

from repo_ready.rate_limit_sim_d24a6_030 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.25).allowed)
        d = bucket.try_acquire(0.5)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.15)
        retry = bucket.try_acquire(0.1 + d.retry_after_s)
        self.assertTrue(retry.allowed)
        self.assertEqual(retry.retry_after_s, 0.0)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_invalid_parameters(self) -> None:
        bad_rates = [0, -1.0, math.inf, math.nan, True, "1"]
        for rate in bad_rates:
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)
        bad_caps = [0, -2.0, math.inf, math.nan, 0.5, None]
        for cap in bad_caps:
            with self.subTest(capacity=cap), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=cap)

    def test_invalid_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for ts in [math.nan, math.inf, -math.inf, None, True]:
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.try_acquire(ts)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(limiter.try_acquire(0.0).allowed)
        d = limiter.try_acquire(0.5)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0.0)
        self.assertFalse(limiter.try_acquire(0.6).allowed)

    def test_window_slides(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.try_acquire(0.0).allowed)
        self.assertFalse(limiter.try_acquire(0.999).allowed)
        self.assertTrue(limiter.try_acquire(1.0).allowed)

    def test_retry_after_points_at_oldest_expiry(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(4.0)
        d = limiter.try_acquire(7.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 3.0)
        self.assertTrue(limiter.try_acquire(10.0).allowed)

    def test_denied_requests_not_recorded(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=2.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(1.0)
        self.assertTrue(limiter.try_acquire(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit in [0, -1, 1.5, True, None]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in [0, -1.0, math.inf, math.nan, "1"]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire(1.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        report = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, True, False],
        )
        self.assertEqual(len(report.decisions), 5)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.decisions, ())

    def test_sliding_window_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [0.0, 0.1, 0.2, 1.5])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertAlmostEqual(report.decisions[2].retry_after_s, 0.8)

    def test_generator_trace_accepted(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), (t * 1.0 for t in range(3)))
        self.assertEqual(report.total, 3)

    def test_invalid_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, math.nan])
        # Nothing was consumed by the rejected traces.
        self.assertTrue(bucket.try_acquire(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
