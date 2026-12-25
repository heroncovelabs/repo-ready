import unittest

from repo_ready.rate_limit_sim_d25o5_175 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        results = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results[:3]], [2.0, 1.0, 0.0])

    def test_denied_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.0, 0.5))

    def test_refill_is_proportional_and_capped(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        half = bucket.try_acquire(0.5)
        self.assertTrue(half.allowed)
        self.assertAlmostEqual(half.remaining, 0.0)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        # A long idle period refills only up to capacity.
        self.assertEqual(bucket.try_acquire(100.0).remaining, 1.0)
        self.assertEqual(bucket.try_acquire(100.0).remaining, 0.0)
        self.assertFalse(bucket.try_acquire(100.0).allowed)

    def test_fractional_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(5.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 5.0)
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_rejected_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.25).allowed)
        self.assertAlmostEqual(bucket.try_acquire(0.25 + 0.75).retry_after_s, 0.0)

    def test_equal_timestamps_are_monotonic(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        self.assertTrue(bucket.try_acquire(1.0).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        bad = [
            (0.0, 1.0),
            (-1.0, 1.0),
            (1.0, 0.0),
            (1.0, -2.0),
            (1.0, 0.5),
            (float("nan"), 1.0),
            (1.0, float("inf")),
            ("1", 1.0),
            (True, 1.0),
        ]
        for rate, capacity in bad:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_non_monotonic_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.9)

    def test_invalid_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for bad in (float("nan"), float("-inf"), None, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.try_acquire(0.0), Decision(0.0, True, 1.0, 0.0))
        self.assertEqual(window.try_acquire(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(window.try_acquire(2.0), Decision(2.0, False, 0.0, 8.0))

    def test_window_slides_and_frees_slots(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        # At t=10 the event at 0.0 sits exactly on the window edge and expires.
        self.assertTrue(window.try_acquire(10.0).allowed)
        self.assertFalse(window.try_acquire(10.5).allowed)
        self.assertTrue(window.try_acquire(11.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertFalse(window.try_acquire(1.0).allowed)
        self.assertFalse(window.try_acquire(4.0).allowed)
        self.assertTrue(window.try_acquire(5.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        bad = [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            (2, 0.0),
            (2, -1.0),
            (2, float("nan")),
        ]
        for limit, window_s in bad:
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window_s)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(3.0)
        with self.assertRaises(ValueError):
            window.try_acquire(2.0)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 2.0]
        result = simulate_token_bucket(trace, rate_per_s=2.0, capacity=2.0)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, True],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 3 / 7)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 0.5)
        self.assertEqual([d.timestamp for d in result.decisions], trace)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate_per_s=1.0, capacity=1.0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_invalid_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, float("nan")], rate_per_s=1.0, capacity=1.0)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 1.0, 2.0, 10.5]
        result = simulate_sliding_window(trace, limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 8.0)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejected, 0)

    def test_invalid_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([3.0, 1.0], limit=1, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
