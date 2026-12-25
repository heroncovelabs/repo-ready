import unittest

from repo_ready.rate_limit_sim_d25o2_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2, capacity=3), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual((report.total, report.allowed, report.denied), (4, 3, 1))
        self.assertAlmostEqual(report.rejection_rate, 0.25)

    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.acquire(0.25 + denied.retry_after_s).allowed)

    def test_refill_precision_over_many_small_steps(self) -> None:
        trace = [i / 10 for i in range(101)]
        report = simulate(TokenBucket(rate_per_s=10, capacity=1), trace)
        self.assertEqual(report.denied, 0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (1, 0.5),
                               (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10), [0, 1, 2, 3, 4])
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(report.decisions[-1].retry_after_s, 8.5)
        self.assertAlmostEqual(report.max_retry_after_s, 8.5)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0, 1, 2, 3):
            limiter.acquire(t)
        denied = limiter.acquire(12.4)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1)
        self.assertTrue(limiter.acquire(12.4 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.acquire(0.0)
        limiter.acquire(0.5)
        self.assertEqual(limiter.acquire(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1.5, 1), (True, 1), (1, 0), (1, -1),
                              (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, bad])

    def test_limiter_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(rate_per_s=1, capacity=1), SlidingWindowCounter(limit=1, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1, capacity=1), [])
        self.assertEqual((report.total, report.denied, report.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
