import math
import unittest

from repo_ready.rate_limit_sim_d25o5_112 import (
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

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.acquire(0.0, cost=3)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.acquire(0.0, cost=4)
        denied = bucket.acquire(0.25, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertTrue(bucket.acquire(0.25 + denied.retry_after_s, cost=2).allowed)

    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 4 + [1.0] * 4 + [(10.0, 2.0)]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False, False, False, True],
        )
        self.assertEqual(result.rejected, 4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": math.nan, "capacity": 1},
            {"rate_per_s": 1, "capacity": math.inf},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost=cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_waits_for_previous_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(11.0)
        self.assertFalse(denied.allowed)
        # Previous weight must drop to 3/4, i.e. at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.acquire(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(2.0)
        denied = limiter.acquire(2.0)
        # Next window starts at 10; previous weight 4 must decay to 3 -> t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertTrue(limiter.acquire(2.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"limit": 0, "window_s": 1},
            {"limit": 1, "window_s": 0},
            {"limit": -2, "window_s": 1},
            {"limit": 1, "window_s": math.inf},
            {"limit": "5", "window_s": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).acquire(0.0, cost=3)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_rejected_without_consuming(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 0.5])
        self.assertEqual(bucket.acquire(1.0).remaining, 1.0)

    def test_trace_before_last_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.acquire(4.9)

    def test_invalid_trace_entries(self) -> None:
        for trace in ([math.nan], [math.inf], ["1"], [(1.0,)], [(1.0, 0)], [True]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1, capacity=2), trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual((result.total, result.rejection_rate), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
