import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_048 import (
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
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=10, initial_tokens=0)
        bucket.check(0.0)
        for step in range(1, 1001):
            decision = bucket.check(step * 0.001)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5, places=9)
        self.assertTrue(bucket.check(2.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.check(0.0)
        decision = bucket.check(1000.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.check(0.0)
        bucket.check(0.0)
        denied = bucket.check(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).check(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (1, 0.5),
                               (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)
        for initial in (-1, 6, math.nan):
            with self.subTest(initial=initial):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=5, initial_tokens=initial)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_retry_after_waits_for_next_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(2.0)
        denied = limiter.check(5.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10.0; 4 * (1 - f) + 1 <= 4 needs f >= 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 7.5)
        self.assertFalse(limiter.check(12.0).allowed)
        self.assertTrue(limiter.check(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_window_from_previous_weight(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.check(9.0)
        limiter.check(13.0)  # estimate 4 * 0.7 = 2.8 -> allowed, current = 1
        denied = limiter.check(14.0)  # estimate 4 * 0.6 + 1 = 3.4
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.6)
        # Needs 4 * (1 - f) + 1 + 1 <= 4 -> f >= 0.5 -> t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.check(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.check(0.0)
        limiter.check(0.0)
        self.assertEqual(limiter.check(5.0).remaining, 1.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0),
                              (1, 0.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.tokens, 2.0)

    def test_trace_must_not_precede_limiter_state(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.check(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [6.0, 4.0])
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        self.assertEqual(limiter.last_timestamp, 5.0)

    def test_non_finite_or_non_numeric_timestamps_raise(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, bad])

    def test_direct_check_rejects_backwards_time(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.check(1.0)
        with self.assertRaises(ValueError):
            bucket.check(0.999)

    def test_empty_trace_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.25, 1.0, 1.0, 3.5]
        first = simulate(TokenBucket(rate_per_s=2.0, capacity=2), trace)
        second = simulate(TokenBucket(rate_per_s=2.0, capacity=2), trace)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.max_retry_after_s, 0.5)


if __name__ == "__main__":
    unittest.main()
