import unittest

from repo_ready.rate_limit_sim_d25o3_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
        decisions = [bucket.acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
        for _ in range(5):
            bucket.acquire(0.0)
        denied = bucket.acquire(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.acquire(0.0 + denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=4.0)
        bucket.acquire(0.0, cost=3.0)
        denied = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        early = bucket.acquire(9.99)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.999)
        self.assertAlmostEqual(early.retry_after_s, 0.01)
        on_time = bucket.acquire(10.0)
        self.assertTrue(on_time.allowed)
        self.assertEqual(on_time.remaining, 0.0)

    def test_fractional_rate_refills_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=3.0)
        for _ in range(3):
            bucket.acquire(0.0)
        self.assertTrue(bucket.acquire(1.0 / 3.0).allowed)
        self.assertFalse(bucket.acquire(1.0 / 3.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.5, 1.5, 1.5]
        first = simulate(TokenBucket(2.0, 2.0), trace)
        second = simulate(TokenBucket(2.0, 2.0), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [limiter.acquire(t) for t in (0.0, 1.0, 2.0, 3.0, 4.0)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in decisions], [3.0, 2.0, 1.0, 0.0, 0.0])

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(4.0)
        self.assertAlmostEqual(denied.retry_after_s, 8.5)
        self.assertFalse(limiter.acquire(12.4).allowed)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.acquire(0.5)
        decision = limiter.acquire(1.75)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 2.5 - 1)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 3.0), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False, False, True]
        )
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 6)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_sliding_window_trace(self) -> None:
        result = simulate(SlidingWindowCounter(2, 1.0), [0.0, 0.1, 0.2, 0.3], cost=1)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[2].timestamp, 0.2)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)


class TestValidation(unittest.TestCase):
    BAD_POSITIVE = (0, -1, -0.5, float("nan"), float("inf"), True, "1", None)

    def test_token_bucket_rejects_invalid_parameters(self) -> None:
        for value in self.BAD_POSITIVE:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)

    def test_sliding_window_rejects_invalid_parameters(self) -> None:
        for value in self.BAD_POSITIVE:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=value, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 2.5, float("nan")):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=cost)

    def test_rejects_non_monotonic_acquire(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_rejects_invalid_timestamps(self) -> None:
        for value in (float("nan"), float("inf"), "1.0", None, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, 1.0).acquire(value)

    def test_invalid_trace_fails_before_mutating_state(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_must_not_precede_limiter_history(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        bucket.acquire(3.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 4.0])
        self.assertEqual(bucket.tokens, 1.0)


if __name__ == "__main__":
    unittest.main()
