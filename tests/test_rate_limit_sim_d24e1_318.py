import math
import unittest

from repo_ready.rate_limit_sim_d24e1_318 import (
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
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.1)
        # 0.3 s at 10 tokens/s refills 3 tokens, capped at capacity 2.
        self.assertTrue(bucket.request(0.3).allowed)
        self.assertAlmostEqual(bucket.tokens, 1.0)
        # Repeated fractional refills accumulate without drift.
        bucket = TokenBucket(rate_per_s=3.0, capacity=1, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
        allowed = [bucket.request(i / 3).allowed for i in range(1, 31)]
        self.assertEqual(allowed, [True] * 30)

    def test_retry_after_is_sufficient_and_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertAlmostEqual(denied.remaining, 0.25)
        self.assertTrue(bucket.request(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(bucket.request(1.0, cost=3).allowed)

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
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_capped_at_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(limiter.request(5.0).allowed)
        # At t=15 the previous window still weighs 4 * 0.5 = 2.
        first = limiter.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - f) + 2 + 1 <= 4, i.e. f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(17.4).allowed)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(3.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; needs 2 * (1 - f) + 1 <= 2, i.e. f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertTrue(limiter.request(3.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.request(0.5).allowed)
        decision = limiter.request(2.1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), ("3", 1)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 3.0)
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, math.inf])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 1.0, 1.0, 3.5]
        first = simulate(TokenBucket(rate_per_s=2, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=2, capacity=2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
