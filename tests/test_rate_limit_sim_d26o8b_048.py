import unittest

from repo_ready.rate_limit_sim_d26o8b_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBursts(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        decision = bucket.try_acquire(5.0)
        self.assertEqual(decision.retry_after_s, 0.0)
        self.assertEqual(decision.timestamp, 5.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision_partial_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.2).allowed)
        self.assertTrue(bucket.try_acquire(0.25).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.try_acquire(100.0).remaining, 0.0)

    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_initial_tokens_limits_start(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0, initial_tokens=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_in_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        first = window.try_acquire(0.0)
        second = window.try_acquire(1.0)
        third = window.try_acquire(2.0)
        self.assertEqual([first.allowed, second.allowed, third.allowed], [True, True, False])
        self.assertEqual(second.remaining, 0.0)
        self.assertEqual(first.remaining, 1.0)

    def test_retry_after_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(4.0)
        denied = window.try_acquire(7.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 3.0)
        self.assertEqual(denied.remaining, 0.0)

    def test_window_slides_and_frees_slots(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertFalse(window.try_acquire(4.9).allowed)
        self.assertTrue(window.try_acquire(5.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        self.assertTrue(window.try_acquire(2.0).allowed)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        report = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, False, True],
        )
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertEqual(report.rejection_rate, 0.4)

    def test_empty_trace(self) -> None:
        report = simulate_trace(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.total, 0)
        self.assertEqual(report.rejection_rate, 0.0)

    def test_accepts_generator_trace(self) -> None:
        report = simulate_trace(SlidingWindowCounter(2, 1.0), (t * 0.1 for t in range(3)))
        self.assertEqual(report.allowed, 2)
        self.assertEqual(report.denied, 1)

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [1.0, 0.5])
        self.assertTrue(bucket.try_acquire(1.0).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        for kwargs in (
            {"rate_per_s": 0.0, "capacity": 1.0},
            {"rate_per_s": -1.0, "capacity": 1.0},
            {"rate_per_s": float("nan"), "capacity": 1.0},
            {"rate_per_s": float("inf"), "capacity": 1.0},
            {"rate_per_s": "2", "capacity": 1.0},
            {"rate_per_s": True, "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": 0},
            {"rate_per_s": 1.0, "capacity": -2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_token_bucket_rejects_bad_initial_tokens(self) -> None:
        for initial in (-0.1, 3.0, float("nan")):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=initial)

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -1.0, float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for bad in (float("nan"), float("inf"), None, "0.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(1, 1.0), [0.0, float("nan")])

    def test_decreasing_timestamp_rejected_by_limiters(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(3.0)
        with self.assertRaises(ValueError):
            window.try_acquire(2.0)
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(3.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(2.0)


if __name__ == "__main__":
    unittest.main()
