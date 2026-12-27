import math
import unittest

from repo_ready.rate_limit_sim_d27n2_086 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total_requests, 7)
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        partial = bucket.request(0.05)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.5)
        refilled = bucket.request(0.1)
        self.assertTrue(refilled.allowed)
        self.assertAlmostEqual(refilled.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1.0, 1), (1.0, 0), (1.0, 0.5), (math.nan, 1), (1.0, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected_count, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=15 the previous window counts 4 * 0.5 = 2, leaving room for 2.
        result = simulate(limiter, [15.0, 15.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.decisions[0].remaining, 1.0)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.request(11.0)
        # estimate = 4 * 0.9 = 3.6; need <= 3, i.e. weight <= 0.75 at t=12.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_window_boundary(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [6.0, 6.0])
        denied = limiter.request(8.0)
        # Window [0, 10) becomes previous at t=10 and must decay to 1 by t=15.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertTrue(limiter.request(2.5).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, -2.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_invalid_timestamps(self) -> None:
        for trace in [[math.nan], [0.0, math.inf], ["1.0"], [None]]:
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_aggregated(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)


if __name__ == "__main__":
    unittest.main()
