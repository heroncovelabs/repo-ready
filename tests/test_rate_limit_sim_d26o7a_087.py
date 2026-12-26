import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(0.15)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5, places=12)
        # Refill is capped at capacity after a long idle period.
        self.assertAlmostEqual(bucket.acquire(100.0).remaining, 1.0, places=12)

    def test_many_small_refills_accumulate_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        decisions = [bucket.acquire(i * 0.01) for i in range(11)]
        self.assertFalse(any(d.allowed for d in decisions[:-1]))
        self.assertTrue(decisions[-1].allowed)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=1)
        denied = bucket.acquire(0.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 3.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual(result.rejected, 4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": math.nan, "capacity": 1},
            {"rate_per_s": math.inf, "capacity": 1},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": "1", "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": 1, "capacity": -2},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost=cost)

    def test_non_monotonic_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.9)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(limiter.acquire(5.0).allowed)
        # At t=15 the previous window still weighs 4 * 0.5 = 2.
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(5.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)
        # Needs 4 * (1 - f) + 2 + 1 <= 4, so f >= 0.75, i.e. t = 17.5.
        denied = limiter.acquire(15.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.acquire(17.4).allowed)
        self.assertTrue(limiter.acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(2.0)
        denied = limiter.acquire(2.0)
        # Next window: 4 * (1 - f) + 1 <= 4 needs f >= 0.25, i.e. t = 12.5.
        self.assertAlmostEqual(denied.retry_after_s, 10.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1), (-1, 1), (1, 0), (1, -5), (math.inf, 1), (1, math.nan)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).acquire(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_fails_before_applying(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The bucket was not touched, so it is still full.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_finite_or_non_numeric_timestamps(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1), [0.0, bad])

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 1.3, 1.3, 1.3, 2.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
