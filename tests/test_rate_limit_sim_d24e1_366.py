import unittest

from repo_ready.rate_limit_sim_d24e1_366 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        # Ten steps of 0.1 s accumulate float drift; one token must still refill.
        times = [round(0.1 * i, 10) for i in range(1, 11)]
        decisions = [bucket.acquire(t) for t in times]
        self.assertTrue(all(d.allowed for d in decisions))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": float("nan"), "capacity": 1},
            {"rate_per_s": 1, "capacity": float("inf")},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 1, "cost": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5, 75% of the previous window overlaps: 4 * 0.75 = 3 used.
        allowed = limiter.acquire(12.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need previous weight <= 3: 4 * (1 - e / 10) <= 3  ->  e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        # Wait 4 s to t=10, then 2 * (1 - x / 10) <= 1 -> x >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_long_gap_clears_both_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": 1, "window_s": -1},
            {"limit": 1, "window_s": float("nan")},
            {"limit": 1, "window_s": 1, "cost": 0},
            {"limit": 1, "window_s": 1, "cost": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_trace_earlier_than_limiter_state_is_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.acquire(4.9)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for trace in ([float("nan")], [float("inf")], ["1.0"], [None]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1.0, capacity=1), trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_and_reports_max_retry_after(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.5, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)
        self.assertEqual(first.allowed, 3)


if __name__ == "__main__":
    unittest.main()
