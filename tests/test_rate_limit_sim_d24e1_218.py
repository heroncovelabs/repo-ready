import math
import unittest

from repo_ready.rate_limit_sim_d24e1_218 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        for _ in range(3):
            bucket.acquire(0.0)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertTrue(bucket.acquire(0.1).allowed)
        self.assertAlmostEqual(bucket.acquire(0.1).remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 3.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.acquire(0.0, cost=4)
        denied = bucket.acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=15 the previous window contributes 4 * 0.5 = 2.
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(2.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 4 * (1 - e/10) + 1 <= 4 -> e = 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(9.0)
        limiter.acquire(14.0)  # estimate 4 * 0.6 = 2.4 + 1 -> allowed
        denied = limiter.acquire(14.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 + 1 <= 4 -> e = 5.0, i.e. t=15.
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_previous_window_kept_for_fractional_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=0.1)
        limiter.acquire(0.25)
        limiter.acquire(0.25)
        # At t=0.31 the previous window still contributes 2 * 0.9 = 1.8.
        self.assertFalse(limiter.acquire(0.31).allowed)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertIsInstance(report, SimulationReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True, False])
        self.assertEqual((report.total, report.allowed, report.rejected), (6, 3, 3))
        self.assertAlmostEqual(report.rejection_rate, 0.5)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)
        self.assertEqual([d.timestamp for d in report.decisions], trace)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.3, 2.0, 2.05]
        first = simulate(SlidingWindowCounter(2, 1.0), trace)
        second = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (1, math.nan), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1.0), (1, math.inf), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.acquire(0.0, cost=cost)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, 1.0, 0.5])
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_invalid_trace_values(self) -> None:
        for trace in ([0.0, math.nan], [math.inf], [0.0, "1"], [False]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), trace)

    def test_acquire_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            limiter.acquire(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.acquire(4.9)

    def test_trace_before_limiter_clock_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [9.0, 11.0])


if __name__ == "__main__":
    unittest.main()
