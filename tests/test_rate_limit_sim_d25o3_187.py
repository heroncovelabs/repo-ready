import math
import unittest

from repo_ready.rate_limit_sim_d25o3_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in report.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.request(0.2).allowed)
        # 0.3 - 0.2 is slightly below 0.1 in binary floating point.
        self.assertTrue(bucket.request(0.3).allowed)
        denied = bucket.request(0.35)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertFalse(bucket.request(0.1 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_sustained_rate_after_burst(self) -> None:
        trace = [0.0] * 3 + [0.5 * i for i in range(1, 9)]
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        # After the burst drains the bucket, every other half-second request passes.
        self.assertEqual(report.allowed, 3 + 4)
        self.assertEqual(report.rejected, 4)
        self.assertAlmostEqual(report.max_retry_after_s, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual(
            [d.allowed for d in report.decisions], [True] * 3 + [False] * 2
        )
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0, 0])
        self.assertEqual(report.rejected, 2)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.request(5.0).allowed)
        # At t=12.5, 75% of the previous window overlaps: estimate = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Previous weight must fall to 3/4, i.e. 2.5 s into the new window.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous weight must drop to 1/2 at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (math.nan, 1),
            (math.inf, 1),
            (1.0, 0),
            (1.0, -2),
            (1.0, 0.5),
            (True, 1),
            ("1", 1),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (1, 0),
            (1, -1.0),
            (1, math.inf),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_rejected_before_any_decision(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The bucket is untouched, so its single token is still available.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for ts in (math.nan, math.inf, None, True):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [ts])

    def test_backwards_request_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)
                with self.assertRaises(ValueError):
                    simulate(limiter, [3.0, 6.0])

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
