import math
import unittest

from repo_ready.rate_limit_sim_d24e1_342 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.decisions[5].retry_after_s, 0.5)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        early = bucket.request(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001, places=9)
        on_time = bucket.request(10.0)
        self.assertTrue(on_time.allowed)
        self.assertAlmostEqual(on_time.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.request(0.0)
        result = simulate(bucket, [1000.0] * 3)
        self.assertEqual(result.allowed, 2)
        self.assertEqual(result.rejected, 1)

    def test_retry_after_is_honoured(self) -> None:
        bucket = TokenBucket(rate_per_s=4, capacity=1)
        bucket.request(1.0)
        denied = bucket.request(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15, places=9)
        self.assertTrue(bucket.request(1.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 5), (-1, 5), (1, 0), (1, -2), (1, 0.5),
                               (math.nan, 5), (math.inf, 5), (1, math.inf),
                               (True, 5), ("1", 5)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0, 0.0])

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0, places=9)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        denied = limiter.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 12.5, places=9)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=9)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        result = simulate(limiter, [5.0, 5.0, 5.0])
        self.assertEqual(result.allowed, 2)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 10), (-3, 10), (0.5, 10), (4, 0), (4, -1),
                              (4, math.nan), (math.inf, 10), (4, False)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 0.4)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The trace is rejected before any request is applied.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_invalid_timestamps(self) -> None:
        for trace in ([math.nan], [0.0, math.inf], ["1.0"], [True]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1), trace)

    def test_direct_request_rejects_time_travel(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=1),
                        SlidingWindowCounter(limit=1, window_s=1)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(4.0)


if __name__ == "__main__":
    unittest.main()
