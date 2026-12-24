import math
import unittest

from repo_ready.rate_limit_sim_d24e1_054 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        half = bucket.acquire(0.125)
        self.assertFalse(half.allowed)
        self.assertEqual(half.remaining, 0.5)
        full = bucket.acquire(0.25)
        self.assertTrue(full.allowed)
        self.assertEqual(full.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2.0)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(1.0)
        self.assertEqual(denied, Decision(1.0, False, 1.0, 0.5))
        self.assertTrue(bucket.acquire(1.0 + denied.retry_after_s).allowed)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0)
        self.assertEqual(bucket.acquire(0.0, cost=3.0).remaining, 1.0)
        denied = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        # At t=15 half of the previous window overlaps: estimate 2, one more fits.
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 8.5)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_previous_window_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.5)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertEqual(result.rejection_rate, 0.4)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.decisions, ())

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, 1.3, 1.3, 2.9]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    BAD_POSITIVE = (0, -1.0, math.nan, math.inf, True, "1", None)

    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        for value in self.BAD_POSITIVE:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        for value in self.BAD_POSITIVE:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=value, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_bad_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1.0, 2.5, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=cost)

    def test_non_monotonic_trace_fails_before_any_decision(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_rejects_non_finite_timestamps(self) -> None:
        for timestamp in (math.nan, math.inf, "0", None):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [timestamp])

    def test_acquire_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)


if __name__ == "__main__":
    unittest.main()
