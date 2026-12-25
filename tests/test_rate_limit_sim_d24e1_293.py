import math
import unittest

from repo_ready.rate_limit_sim_d24e1_293 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1.0, initial_tokens=0.0)
        bucket.acquire(0.0)
        for step in range(1, 10):
            decision = bucket.acquire(step * 1.0)
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, step * 0.1, places=12)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1.0 - 0.3) / 3.0)
        self.assertFalse(bucket.acquire(0.1 + denied.retry_after_s * 0.99).allowed)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0, initial_tokens=1.0)
        decision = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 1.0)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate": 0.0, "capacity": 1.0},
            {"rate": -1.0, "capacity": 1.0},
            {"rate": 1.0, "capacity": 0.0},
            {"rate": math.nan, "capacity": 1.0},
            {"rate": 1.0, "capacity": math.inf},
            {"rate": True, "capacity": 1.0},
            {"rate": 1.0, "capacity": 1.0, "initial_tokens": 2.0},
            {"rate": 1.0, "capacity": 1.0, "initial_tokens": -0.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.acquire(math.nan)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=12.5, 75% of the previous window still overlaps: 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 1 <= 4, i.e. f >= 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [6.0, 6.0])
        denied = limiter.acquire(6.0)
        self.assertFalse(denied.allowed)
        # Wait 4s to reach the next window, then 2 * (1 - f) + 1 <= 2 needs f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(6.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1.0), (-1, 1.0), (1, 0.0), (1, -2.0), (math.inf, 1.0), (1, math.nan)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window_s)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3.0)


class TestSimulate(unittest.TestCase):
    def test_accepts_cost_pairs_and_reports_stats(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=3.0), [(0.0, 2.0), (0.0, 2.0), (1.0, 2.0)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertEqual(result.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was not touched, so the first request still sees a full bucket.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_malformed_trace_entries(self) -> None:
        for trace in ([(0.0,)], [(0.0, -1.0)], [math.inf], ["1.0"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1.0, capacity=1.0), trace)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.5, 1.5, 1.5, 3.0]
        first = simulate(TokenBucket(rate=2.0, capacity=2.0), trace)
        second = simulate(TokenBucket(rate=2.0, capacity=2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
