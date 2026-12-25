import unittest

from repo_ready.rate_limit_sim_d25o3_036 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        results = [bucket.allow(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results], [2, 1, 0, 0])

    def test_rejected_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertEqual(denied.remaining, 0)

    def test_allowed_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_refill_precision_fractional_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        partial = bucket.allow(0.25)  # 0.5 token refilled: not enough
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.retry_after_s, 0.25)
        self.assertTrue(bucket.allow(0.5).allowed)  # 1.0 token refilled

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.allow(0.0)
        bucket.allow(0.0)
        after_long_idle = bucket.allow(1000.0)
        self.assertTrue(after_long_idle.allowed)
        self.assertEqual(after_long_idle.remaining, 1)
        self.assertTrue(bucket.allow(1000.0).allowed)
        self.assertFalse(bucket.allow(1000.0).allowed)

    def test_sustained_rate_paces_requests(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        timestamps = [0.0, 0.1, 0.5, 1.0, 1.4]
        result = simulate(bucket, timestamps)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True, True, False])

    def test_timestamp_equal_to_previous_is_accepted(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.allow(5.0).allowed)
        self.assertFalse(bucket.allow(5.0).allowed)

    def test_non_monotonic_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.allow(10.0)
        with self.assertRaises(ValueError):
            bucket.allow(9.5)

    def test_invalid_parameters_raise(self) -> None:
        for rate in (0, -1.0, float("nan"), float("inf"), True, "2"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)  # type: ignore[arg-type]
        for capacity in (0.0, -2.0, float("nan"), None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)  # type: ignore[arg-type]

    def test_invalid_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.allow(bad)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        first = window.allow(0.0)
        second = window.allow(1.0)
        third = window.allow(2.0)
        self.assertEqual([first.allowed, second.allowed, third.allowed], [True, True, False])
        self.assertEqual([first.remaining, second.remaining, third.remaining], [1, 0, 0])

    def test_retry_after_until_oldest_leaves_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.allow(0.0)
        window.allow(1.0)
        denied = window.allow(2.0)
        self.assertAlmostEqual(denied.retry_after_s, 8.0)

    def test_slot_frees_when_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.allow(0.0)
        window.allow(1.0)
        self.assertTrue(window.allow(10.0).allowed)  # request at 0.0 left the window
        denied = window.allow(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_denied_requests_are_not_counted(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.allow(0.0).allowed)
        self.assertFalse(window.allow(1.0).allowed)
        self.assertFalse(window.allow(2.0).allowed)
        self.assertTrue(window.allow(5.0).allowed)

    def test_non_monotonic_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        window.allow(4.0)
        with self.assertRaises(ValueError):
            window.allow(3.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit in (0, -1, 1.5, True, None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window_s in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_invalid_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.allow(float("nan"))


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_aggregate_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertIsInstance(result.decisions[0], Decision)
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 6)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual((result.total, result.allowed, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_generator_trace_and_decision_fields(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=4.0)
        result = simulate(window, (t for t in (0.0, 1.0, 4.0)))
        self.assertEqual(
            result.decisions,
            (
                Decision(timestamp=0.0, allowed=True, retry_after_s=0.0, remaining=0),
                Decision(timestamp=1.0, allowed=False, retry_after_s=3.0, remaining=0),
                Decision(timestamp=4.0, allowed=True, retry_after_s=0.0, remaining=0),
            ),
        )
        self.assertEqual((result.allowed, result.rejected), (2, 1))

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
