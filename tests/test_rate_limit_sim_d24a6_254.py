import math
import unittest

from repo_ready.rate_limit_sim_d24a6_254 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)

        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)

        # Ten small steps of 1s at 0.1 tokens/s must add up to exactly one token.
        for step in range(1, 10):
            decision = bucket.acquire(float(step))
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, step * 0.1, places=12)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0, initial_tokens=0.0)
        decision = bucket.acquire(0.0, cost=2.0)

        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertFalse(bucket.acquire(0.49, cost=2.0).allowed)
        self.assertTrue(bucket.acquire(0.5, cost=2.0).allowed)

    def test_retry_after_exactly_is_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1.0)
        bucket.acquire(0.1)
        decision = bucket.acquire(0.2)
        self.assertFalse(decision.allowed)
        self.assertTrue(bucket.acquire(0.2 + decision.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=bad)
        for bad_initial in (-0.1, 2.0, math.nan):
            with self.subTest(initial=bad_initial), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=1.0, initial_tokens=bad_initial)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for bad in (0.0, -1.0, 3.0, math.nan):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                bucket.acquire(0.0, cost=bad)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.999)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=1.0), [0.0] * 12)

        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0.0)
        self.assertFalse(result.decisions[10].allowed)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        simulate(limiter, [0.0] * 10)

        # At t=1.25 the previous window still counts 75%: 7.5 used, 2.5 left.
        decision = limiter.acquire(1.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5)

    def test_retry_after_waiting_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        result = simulate(limiter, [0.0] * 11)
        denied = result.decisions[-1]

        self.assertAlmostEqual(denied.retry_after_s, 1.1)
        self.assertFalse(limiter.acquire(1.09).allowed)
        self.assertTrue(limiter.acquire(denied.retry_after_s).allowed)

    def test_retry_after_waiting_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        simulate(limiter, [0.0] * 10 + [1.1])
        denied = limiter.acquire(1.1)

        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1)
        self.assertTrue(limiter.acquire(1.1 + denied.retry_after_s).allowed)

    def test_long_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for bad in (0, -5, math.nan, math.inf, False, None):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
            with self.subTest(window=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_cost_above_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).acquire(0.0, cost=3.0)

    def test_backwards_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(1.0)
        with self.assertRaises(ValueError):
            limiter.acquire(0.5)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0, 3.0])

        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 6)
        self.assertEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.3, 0.3, 0.3, 1.7, 2.0, 2.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_before_applying(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was not advanced, so an earlier timestamp is still valid.
        self.assertTrue(bucket.acquire(0.5).allowed)

    def test_invalid_trace_values(self) -> None:
        for bad in (math.nan, math.inf, "0", None):
            with self.subTest(timestamp=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
