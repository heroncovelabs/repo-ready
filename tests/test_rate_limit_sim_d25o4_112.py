import math
import unittest

from repo_ready.rate_limit_sim_d25o4_112 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate_per_s=2, capacity=5), [0.0] * 7)
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual((report.total, report.allowed, report.rejected), (7, 5, 2))
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        report = simulate(bucket, [0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0])
        self.assertEqual(
            [d.allowed for d in report.decisions], [True, True, True, True, True, True, False]
        )

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1)
        trace = [k * 0.1 for k in range(1000)]
        report = simulate(bucket, trace)
        self.assertEqual(report.rejected, 0)

    def test_fractional_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(3.0)
        self.assertAlmostEqual(denied.remaining, 0.3)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertFalse(bucket.request(9.99).allowed)
        self.assertTrue(bucket.request(10.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 4 + [False])
        self.assertEqual([d.remaining for d in report.decisions], [3, 2, 1, 0, 0])

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        report = simulate(limiter, [0.0] * 5)
        denied = report.decisions[-1]
        # Next window starts at 10; previous weight 4 * (1 - f) + 1 <= 4 at f = 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 12.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_when_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        simulate(limiter, [9.0] * 4)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1)
        simulate(limiter, [0.5] * 10)
        decision = limiter.request(1.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        report = simulate(limiter, [0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
        self.assertEqual(
            [d.allowed for d in report.decisions], [True, True, False, True, True, False]
        )


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(1, 1), [])
        self.assertEqual(report, SimulationReport((), 0, 0, 0, 0.0, 0.0))

    def test_decision_fields_and_max_retry(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1, capacity=1), [0.0, 0.0, 0.5])
        self.assertEqual(report.decisions[0], Decision(0.0, True, 0.0, 0.0))
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.2, 0.9, 1.4, 1.4, 3.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestInvalidInputs(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_capacity_below_one_request(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1, capacity=0.5)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0.5, window_s=1)

    def test_non_monotonic_trace_fails_without_consuming_quota(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 1.0)

    def test_trace_before_last_seen_timestamp(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])
        with self.assertRaises(ValueError):
            limiter.request(4.9)

    def test_invalid_timestamps(self) -> None:
        for bad in ([math.nan], [math.inf], ["1"], [True], "0", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), bad)


if __name__ == "__main__":
    unittest.main()
