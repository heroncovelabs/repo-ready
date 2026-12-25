import math
import unittest

from repo_ready.rate_limit_sim_d25o2_112 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:4]], [3.0, 2.0, 1.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0)
        for _ in range(4):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        allowed = bucket.try_acquire(0.25)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 1.0)
        after_long_idle = bucket.try_acquire(100.0)
        self.assertEqual(after_long_idle, Decision(100.0, True, 0.0, 1.0))
        self.assertEqual(bucket.try_acquire(100.0).remaining, 0.0)
        self.assertAlmostEqual(bucket.try_acquire(100.0).retry_after_s, 1.0)

    def test_cost_greater_than_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, cost=2.0)
        self.assertEqual(bucket.try_acquire(0.0), Decision(0.0, True, 0.0, 3.0))
        self.assertEqual(bucket.try_acquire(0.0), Decision(0.0, True, 0.0, 1.0))
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters_raise(self) -> None:
        bad_cases = [
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, -2.0, 1.0),
            (1.0, 1.0, 0.0),
            (math.nan, 1.0, 1.0),
            (math.inf, 1.0, 1.0),
            (1.0, math.inf, 1.0),
            (True, 1.0, 1.0),
            ("1", 1.0, 1.0),
            (1.0, 1.0, 2.0),
        ]
        for rate, capacity, cost in bad_cases:
            with self.subTest(rate=rate, capacity=capacity, cost=cost):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity, cost)

    def test_invalid_timestamps_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for bad in (-0.5, math.nan, math.inf, None, "0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.9)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        result = simulate_token_bucket(
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0], rate=1.0, capacity=3.0
        )
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False],
        )
        self.assertEqual(result.decisions[3].retry_after_s, 1.0)
        self.assertEqual(result.decisions[5].retry_after_s, 1.0)
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_invalid_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([1.0, 0.5], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([-1.0], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_enforced_within_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.try_acquire(t) for t in (0.0, 1.0, 2.0, 3.0)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[3].remaining, 0.0)

    def test_denied_retry_after_points_at_window_rollover(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        denied = window.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        # Previous window weighs 2 until t=10 and 1 at t=15, so the next admit is at t=15.
        self.assertAlmostEqual(denied.retry_after_s, 13.0)

    def test_previous_window_weighted_count(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(window.try_acquire(t).allowed)
        # At t=15 the previous window weighs 4 * 0.5 = 2, leaving room for 2.
        self.assertTrue(window.try_acquire(15.0).allowed)
        self.assertTrue(window.try_acquire(15.0).allowed)
        denied = window.try_acquire(15.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.0)

    def test_retry_after_when_previous_window_decays(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            window.try_acquire(t)
        window.try_acquire(15.0)
        window.try_acquire(15.0)
        denied = window.try_acquire(15.0)
        # Admit needs 4*(1-f) + 2 + 1 <= 4, i.e. f >= 0.75, which is t=17.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(window.try_acquire(17.5).allowed)

    def test_window_fully_resets_after_idle_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=5.0)
        window.try_acquire(0.0)
        window.try_acquire(0.0)
        self.assertFalse(window.try_acquire(1.0).allowed)
        self.assertEqual(window.try_acquire(25.0), Decision(25.0, True, 0.0, 1.0))

    def test_invalid_parameters_raise(self) -> None:
        for limit, window_s in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, math.nan)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window_s)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(3.0)
        with self.assertRaises(ValueError):
            window.try_acquire(2.0)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_trace_stats(self) -> None:
        result = simulate_sliding_window([0.0, 0.1, 0.2, 20.0], limit=2, window_s=10.0)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, True]
        )
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.denied, 0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([2.0, 1.0], limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
