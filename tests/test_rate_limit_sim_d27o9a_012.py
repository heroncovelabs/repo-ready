import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_012 import (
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

    def test_refill_precision_with_inexact_float_steps(self) -> None:
        # 0.3 - 0.2 is slightly below 0.1, yet one full token must have refilled.
        timestamps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        result = simulate(TokenBucket(rate_per_s=10.0, capacity=1), timestamps)
        self.assertTrue(all(d.allowed for d in result.decisions))
        self.assertEqual(result.rejected, 0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.acquire(0.0)
        decision = bucket.acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters_rejected(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1.0, 1),
            (math.nan, 1),
            (math.inf, 1),
            (True, 1),
            ("1", 1),
            (1.0, 0),
            (1.0, -2),
            (1.0, 0.5),
            (1.0, math.inf),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.9)
        with self.assertRaises(ValueError):
            bucket.acquire(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.acquire(5.0).allowed)
        # At t=12.5, 75% of the previous window still counts: 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * weight + 0 + 1 <= 4, i.e. weight <= 0.75 at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        denied = limiter.acquire(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * weight + 1 <= 2, i.e. t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.acquire(0.0).allowed)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters_rejected(self) -> None:
        for limit, window_s in [
            (0, 1.0),
            (-3, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (3, 0),
            (3, -1.0),
            (3, math.nan),
        ]:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window_s)


class TestSimulate(unittest.TestCase):
    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 1.3, 1.3, 1.3, 3.0]
        first = simulate(TokenBucket(2.0, 2), trace)
        second = simulate(TokenBucket(2.0, 2), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was not touched by the rejected trace.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_trace_values_rejected(self) -> None:
        for trace in ([math.inf], [None], ["1.0"], [False]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), trace)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
