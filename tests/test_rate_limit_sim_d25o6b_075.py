import unittest

from repo_ready.rate_limit_sim_d25o6b_075 import (
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_is_continuous_and_capped(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.1).allowed)
        decision = bucket.acquire(0.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        capped = bucket.acquire(100.0)
        self.assertAlmostEqual(capped.remaining, 1.0)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        trace = [i * 0.1 for i in range(1000)]
        result = simulate(bucket, trace)
        self.assertEqual(result.rejected, 0)

    def test_retry_after_reports_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertFalse(bucket.acquire(0.2 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(bucket.acquire(0.2 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (1, 0.5), (float("nan"), 1),
                               (float("inf"), 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        with self.assertRaises(ValueError):
            bucket.acquire(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At 12.5 the previous window still weighs 0.75 * 4 = 3.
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
        # Previous weight must fall to 3/4, reached at offset 2.5 -> t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        # Next window starts at 10; current count 2 must decay to 1 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.0).allowed)
        self.assertTrue(limiter.acquire(6.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (0.5, 1.0), (1, 0), (1, -1.0),
                              (1, float("inf")), (None, 1.0)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_statistics(self) -> None:
        trace = bursty_trace(burst_size=4, bursts=3, period_s=2.0, spacing_s=0.1)
        self.assertEqual(len(trace), 12)
        self.assertEqual((trace[0], trace[1], trace[4], trace[8]), (0.0, 0.1, 2.0, 4.0))
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(result.total, 12)
        self.assertEqual(result.allowed + result.rejected, 12)
        self.assertEqual([d.allowed for d in result.decisions[:4]], [True, True, True, False])
        self.assertGreater(result.max_retry_after_s, 0.0)

    def test_is_deterministic(self) -> None:
        trace = bursty_trace(burst_size=5, bursts=4, period_s=3.0, spacing_s=0.05)
        first = simulate(SlidingWindowCounter(limit=6, window_s=4.0), trace)
        second = simulate(SlidingWindowCounter(limit=6, window_s=4.0), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_trace_values(self) -> None:
        for trace in ([0.0, float("nan")], [float("-inf")], ["1.0"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), trace)

    def test_invalid_bursty_trace_parameters(self) -> None:
        for kwargs in (
            {"burst_size": 0, "bursts": 1, "period_s": 1.0},
            {"burst_size": 1, "bursts": 0, "period_s": 1.0},
            {"burst_size": 1, "bursts": 1, "period_s": 0.0},
            {"burst_size": 2, "bursts": 1, "period_s": 1.0, "spacing_s": -0.1},
            {"burst_size": 3, "bursts": 2, "period_s": 1.0, "spacing_s": 0.5},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    bursty_trace(**kwargs)


if __name__ == "__main__":
    unittest.main()
