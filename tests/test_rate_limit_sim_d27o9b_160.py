import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_160 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTests(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)
        self.assertEqual(decisions[5].retry_after_s, 1.0)
        self.assertEqual(decisions[5].remaining, 0.0)

    def test_allowed_decision_has_zero_retry_after(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        decision = bucket.try_acquire(10.0)
        self.assertIsInstance(decision, Decision)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)
        self.assertEqual(decision.remaining, 2.0)
        self.assertEqual(decision.timestamp, 10.0)

    def test_refill_precision_fractional_rate(self):
        bucket = TokenBucket(rate_per_s=0.5, capacity=2.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        granted = bucket.try_acquire(2.0)
        self.assertTrue(granted.allowed)
        self.assertAlmostEqual(granted.remaining, 0.0)

    def test_refill_capped_at_capacity(self):
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        for _ in range(3):
            bucket.try_acquire(0.0)
        self.assertAlmostEqual(bucket.try_acquire(1000.0).remaining, 2.0)
        for _ in range(2):
            self.assertTrue(bucket.try_acquire(1000.0).allowed)
        self.assertFalse(bucket.try_acquire(1000.0).allowed)

    def test_retry_after_for_multi_token_cost(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        self.assertTrue(bucket.try_acquire(0.0, cost=3.0).allowed)
        denied = bucket.try_acquire(0.5, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 1.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.try_acquire(1.0, cost=2.0).allowed)

    def test_denied_request_does_not_consume_tokens(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.25).allowed)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_invalid_parameters_rejected(self):
        for rate in (0, -1.0, math.nan, math.inf, True, "1", None):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)
        for capacity in (0.0, -2.0, math.nan, -math.inf, False, "3"):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_invalid_cost_rejected(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0, math.nan, True):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=cost)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)

    def test_invalid_timestamp_rejected_without_state_change(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for now in (math.nan, math.inf, "0", None, True):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.try_acquire(now)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_non_monotonic_timestamp_rejected(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)


class SlidingWindowCounterTests(unittest.TestCase):
    def test_limit_enforced_within_window(self):
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [counter.try_acquire(t) for t in (0.0, 1.0, 2.0, 3.0)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[2].remaining, 0.0)
        self.assertEqual(decisions[3].remaining, 0.0)

    def test_retry_after_until_oldest_expires(self):
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            counter.try_acquire(t)
        denied = counter.try_acquire(3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)

    def test_window_slides_and_frees_quota(self):
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            counter.try_acquire(t)
        self.assertFalse(counter.try_acquire(9.9).allowed)
        granted = counter.try_acquire(10.0)
        self.assertTrue(granted.allowed)
        self.assertAlmostEqual(granted.remaining, 0.0)
        self.assertFalse(counter.try_acquire(10.5).allowed)
        self.assertTrue(counter.try_acquire(11.0).allowed)

    def test_denied_requests_are_not_recorded(self):
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(1.0).allowed)
        self.assertFalse(counter.try_acquire(4.0).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)

    def test_invalid_parameters_rejected(self):
        for limit in (0, -1, 1.5, True, "2", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0.0, -1.0, math.nan, math.inf, False, "1"):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_invalid_timestamp_and_monotonicity(self):
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(math.nan)
        counter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(1.0)
        self.assertTrue(counter.try_acquire(2.0).allowed)


class SimulateTests(unittest.TestCase):
    def test_bursty_trace_aggregate_stats(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        report = simulate(bucket, trace)
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, False, True, False, False],
        )
        self.assertEqual(report.stats.total, 7)
        self.assertEqual(report.stats.allowed, 3)
        self.assertEqual(report.stats.rejected, 4)
        self.assertAlmostEqual(report.stats.rejection_rate, 4 / 7)
        self.assertAlmostEqual(report.stats.max_retry_after_s, 1.0)

    def test_simulate_window_trace(self):
        counter = SlidingWindowCounter(limit=2, window_s=2.0)
        report = simulate(counter, [0.0, 0.5, 1.0, 2.0, 2.4])
        self.assertEqual(report.stats.allowed, 3)
        self.assertEqual(report.stats.rejected, 2)
        self.assertAlmostEqual(report.stats.rejection_rate, 0.4)
        self.assertAlmostEqual(report.stats.max_retry_after_s, 1.0)
        self.assertEqual(len(report.decisions), 5)

    def test_empty_trace(self):
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.stats.total, 0)
        self.assertEqual(report.stats.rejection_rate, 0.0)
        self.assertEqual(report.stats.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_rejected_without_mutation(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_trace_respects_limiter_history(self):
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(counter, [4.0, 6.0])

    def test_invalid_trace_values_rejected(self):
        for trace in ([math.nan], [0.0, math.inf], [True], ["1.0"], [None]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), trace)

    def test_equal_timestamps_are_monotonic(self):
        report = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False])


if __name__ == "__main__":
    unittest.main()
