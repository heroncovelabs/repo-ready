import math
import unittest

from repo_ready.rate_limit_sim_d25o2_100 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)

        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.decisions[-1].remaining, 0.0)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)

        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

        heavy = bucket.try_acquire(0.25, cost=2)
        self.assertFalse(heavy.allowed)
        self.assertAlmostEqual(heavy.remaining, 0.5)
        self.assertAlmostEqual(heavy.retry_after_s, 0.75)

        self.assertTrue(bucket.try_acquire(0.25 + heavy.retry_after_s, cost=2).allowed)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

        steps = [bucket.try_acquire(i / 10) for i in range(1, 11)]

        self.assertEqual([d.allowed for d in steps], [False] * 9 + [True])
        for i, decision in enumerate(steps[:9], start=1):
            self.assertAlmostEqual(decision.remaining, i / 10)
            self.assertAlmostEqual(decision.retry_after_s, 1 - i / 10)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=3)
        bucket.try_acquire(0.0)

        decision = bucket.try_acquire(1000.0)

        self.assertEqual(decision.remaining, 2.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.try_acquire(0.0)

        self.assertFalse(bucket.try_acquire(0.0, cost=2).allowed)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [5.0] * 11)

        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.decisions[0].remaining, 9.0)
        self.assertFalse(result.decisions[-1].allowed)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.try_acquire(5.0)

        denied = limiter.try_acquire(5.0)

        # In the next window the weight of the 10 previous requests must drop
        # to 9, i.e. 10% into the window at t=11.
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        allowed = limiter.try_acquire(5.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_when_previous_window_weight_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.try_acquire(5.0)
        self.assertTrue(limiter.try_acquire(11.0).allowed)

        denied = limiter.try_acquire(11.0)

        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.try_acquire(11.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays_linearly(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            limiter.try_acquire(0.0)

        decision = limiter.try_acquire(1.5)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.try_acquire(0.0)
        limiter.try_acquire(0.0)

        decision = limiter.try_acquire(5.0)

        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), [0.0] * 5 + [2.0])

        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))

    def test_trace_with_costs(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=4), [(0.0, 3), (0.0, 2), (1.0, 2)])

        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual([d.cost for d in result.decisions], [3.0, 2.0, 2.0])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])

        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 1.3, 1.3, 1.3, 2.9]

        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)

        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_sliding_window_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1.0), (math.inf, 1), (1, math.nan)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_costs(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, math.nan, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=cost), self.assertRaises(ValueError):
                    limiter.try_acquire(0.0, cost=cost)

    def test_time_going_backwards_is_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.try_acquire(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.try_acquire(4.0)

    def test_non_finite_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1).try_acquire(math.nan)

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)

        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])

        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_malformed_trace_entry_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [(0.0, 1.0, 2.0)])


if __name__ == "__main__":
    unittest.main()
