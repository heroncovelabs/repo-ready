import math
import unittest

from repo_ready.rate_limit_sim_d25o6b_112 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2.0, capacity=3), [0.0] * 5)
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual((report.total, report.allowed, report.rejected), (5, 3, 2))
        self.assertAlmostEqual(report.rejection_rate, 0.4)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.3)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.2 + denied.retry_after_s).allowed)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        trace = [k * 0.1 for k in range(100)]
        report = simulate(bucket, trace)
        self.assertEqual(report.rejected, 0)
        early = bucket.request(trace[-1] + 0.09)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.01)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        simulate(bucket, [0.0, 0.0])
        report = simulate(bucket, [100.0, 100.0, 100.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False])
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_within_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 5.0])
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in report.decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(report.rejected, 1)

    def test_retry_after_when_current_window_full(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        report = simulate(counter, [0.0, 1.0, 2.0, 3.0, 5.0])
        denied = report.decisions[-1]
        # 5s to the next window, then 2.5s for the old count to decay to 3.
        self.assertAlmostEqual(denied.retry_after_s, 7.5)
        self.assertFalse(counter.request(12.4).allowed)
        self.assertTrue(counter.request(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_previous_window_decays(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(counter, [9.0] * 4)
        denied = counter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        allowed = counter.request(12.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_weighted_estimate_and_idle_reset(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(counter, [0.0] * 4)
        decision = counter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)
        self.assertEqual(counter.request(40.0), Decision(40.0, True, 0.0, 3.0))


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(report, SimulationReport((), 0, 0, 0, 0.0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.5, 0.5, 0.5, 2.0, 2.01]
        first = simulate(TokenBucket(3.0, 2.0), trace)
        second = simulate(TokenBucket(3.0, 2.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (math.inf, 1), (math.nan, 1), (True, 1),
                               ("1", 1), (1, 0), (1, -2), (1, 0.5), (1, math.inf)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (1.5, 1.0), (True, 1.0),
                              (1, 0.0), (1, -1.0), (1, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 2.0, 1.0])
                self.assertIsNone(limiter.last_timestamp)
                simulate(limiter, [5.0])
                with self.assertRaises(ValueError):
                    simulate(limiter, [4.0])
                with self.assertRaises(ValueError):
                    limiter.request(4.9)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, None, "1.0", False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
