import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((report.total, report.allowed, report.rejected), (7, 5, 2))
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        denied = bucket.request(0.125, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.375)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s, cost=2.0).allowed)

    def test_refill_is_precise_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        bucket.request(0.0)
        timestamps = [i * 0.1 for i in range(1, 101)]
        decisions = [bucket.request(ts, cost=0.01) for ts in timestamps]
        self.assertTrue(all(d.allowed for d in decisions))
        self.assertAlmostEqual(decisions[-1].remaining, 0.0, places=9)
        self.assertFalse(bucket.request(10.0, cost=0.01).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_matches_trace_report(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2.0, capacity=1.0), [0.0, 0.1, 0.5])
        self.assertEqual([d.allowed for d in report.decisions], [True, False, True])
        self.assertAlmostEqual(report.decisions[1].retry_after_s, 0.4)
        self.assertAlmostEqual(report.max_retry_after_s, 0.4)
        self.assertEqual(report.decisions[0].retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0, 1, 2, 3, 5])
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(report.rejected, 1)

    def test_retry_after_waits_for_previous_window_to_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.request(ts)
        denied = limiter.request(5.0)
        self.assertAlmostEqual(denied.retry_after_s, 7.5)
        self.assertFalse(limiter.request(12.0).allowed)
        self.assertTrue(limiter.request(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0, 12.5):
            limiter.request(ts)
        denied = limiter.request(13.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.5)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1.0, window_s=bad)

    def test_rejects_invalid_or_oversized_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2.0, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0.0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3.0)

    def test_rejects_decreasing_timestamps_without_changing_state(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        self.assertEqual(bucket.request(5.0).remaining, 0.0)

    def test_simulate_rejects_bad_trace_before_touching_limiter(self) -> None:
        for trace in ([0.0, 2.0, 1.0], [0.0, float("nan")], [0.0, "1"]):
            with self.subTest(trace=trace):
                limiter = SlidingWindowCounter(limit=1, window_s=1.0)
                with self.assertRaises(ValueError):
                    simulate(limiter, trace)
                self.assertTrue(limiter.request(0.0).allowed)

    def test_empty_trace_reports_zero_rejections(self) -> None:
        report = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((report.total, report.rejected, report.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
