import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o2_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        decisions = [bucket.allow(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        allowed = bucket.allow(0.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)
        self.assertAlmostEqual(bucket.allow(1000.0).remaining, 0.0)
        self.assertFalse(bucket.allow(1000.0).allowed)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(bucket.allow(0.25).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_fractional_capacity_allowed_at_least_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.5)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.0).allowed)

    def test_decision_is_frozen(self) -> None:
        decision = TokenBucket(rate=1.0, capacity=1).allow(0.0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]

    def test_invalid_parameters(self) -> None:
        bad = [
            (0.0, 1),
            (-1.0, 1),
            (float("nan"), 1),
            (float("inf"), 1),
            (True, 1),
            ("1", 1),
        ]
        for rate, capacity in bad:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        for bad in (float("nan"), float("inf"), None, "0", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.allow(bad)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        bucket.allow(10.0)
        with self.assertRaises(ValueError):
            bucket.allow(9.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.allow(0.0)
        second = counter.allow(1.0)
        third = counter.allow(2.0)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 1.0)
        self.assertTrue(second.allowed)
        self.assertEqual(second.remaining, 0.0)
        self.assertFalse(third.allowed)
        self.assertEqual(third.remaining, 0.0)

    def test_retry_after_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.allow(0.0)
        counter.allow(1.0)
        denied = counter.allow(2.0)
        self.assertAlmostEqual(denied.retry_after_s, 8.0)

    def test_window_slides_and_frees_slot(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.allow(0.0)
        counter.allow(1.0)
        self.assertFalse(counter.allow(5.0).allowed)
        self.assertTrue(counter.allow(10.0).allowed)
        self.assertFalse(counter.allow(10.5).allowed)
        self.assertTrue(counter.allow(11.0).allowed)

    def test_denied_requests_do_not_occupy_window(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=4.0)
        self.assertTrue(counter.allow(0.0).allowed)
        self.assertFalse(counter.allow(1.0).allowed)
        self.assertFalse(counter.allow(2.0).allowed)
        self.assertTrue(counter.allow(4.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit in (0, -1, 1.5, True, "2"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -2.0, float("nan"), float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=5.0)
        counter.allow(3.0)
        with self.assertRaises(ValueError):
            counter.allow(2.0)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate_token_bucket(trace, rate=1.0, capacity=2)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_invalid_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate_token_bucket([float("nan")], rate=1.0, capacity=5)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_trace_stats_and_remaining(self) -> None:
        result = simulate_sliding_window([0.0, 1.0, 2.0, 10.5], limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 8.0)
        self.assertEqual(result.decisions[3].remaining, 0.0)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejected, 0)

    def test_invalid_parameters_and_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([1.0, 0.5], limit=1, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
