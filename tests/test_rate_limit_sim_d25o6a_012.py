import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_012 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(result.decisions[4].remaining, 0.0)
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        # Refill starts at the first observed timestamp (t=0); ten 0.1 steps sum to 1.
        for step in range(10):
            self.assertFalse(bucket.request(float(step)).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        self.assertAlmostEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2).request(0.0, cost=3)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2).request(0.0, cost=0)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            window.request(0.0)
        # At t=15 half of the previous window overlaps: estimate = 4 * 0.5 = 2.
        decision = window.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_waits_for_next_window_decay(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(0.0)
        denied = window.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; 2 * (1 - x/10) + 1 <= 2 needs x = 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(window.request(14.9).allowed)
        self.assertTrue(window.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        for _ in range(3):
            window.request(0.0)
        self.assertTrue(window.request(15.0).allowed)
        denied = window.request(16.0)
        self.assertFalse(denied.allowed)
        # 3 * (1 - e/10) + 1 + 1 <= 3 needs e = 20/3, i.e. t = 10 + 20/3.
        self.assertAlmostEqual(denied.retry_after_s, 20 / 3 - 6)
        self.assertTrue(window.request(16.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(0.0)
        self.assertTrue(window.request(5.5).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in [(0, 1.0), (1, 0.0), (-3, 1.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window_s)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_mutating_state(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_empty_trace_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_aggregate_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), [0.0, 0.0, 0.25])
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.7, 1.7, 1.7, 3.3]
        first = simulate(SlidingWindowCounter(2, 1.0), trace)
        second = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
