import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed_count, 5)
        self.assertEqual(result.rejected_count, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 0.1).allowed)
        # Ten 0.1 s increments accumulate to exactly one token despite rounding.
        self.assertTrue(bucket.request(1.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        decision = bucket.request(0.125)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + decision.retry_after_s).allowed)

    def test_initial_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        bucket = TokenBucket(1, 2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected_count, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        # At t=15 the previous window still weighs 4 * 0.5 = 2.
        decisions = [limiter.request(15.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        decision = limiter.request(13.0)  # usage 4 * 0.7 = 2.8 allows one
        self.assertTrue(decision.allowed)
        decision = limiter.request(13.0)  # usage 3.8 -> need prev weight <= 2
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 2.0)
        self.assertTrue(limiter.request(13.0 + decision.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(4.0)
        limiter.request(4.0)
        decision = limiter.request(4.0)
        self.assertFalse(decision.allowed)
        # Next window starts at 10; current count 2 must decay to 1 (5 s more).
        self.assertAlmostEqual(decision.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_gap_of_multiple_windows_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -1), (math.inf, 1), ("3", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=3)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(1, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0, math.inf])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_bursty_trace_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0]
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, True, False, False, True, True, False, False],
        )
        self.assertAlmostEqual(first.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
