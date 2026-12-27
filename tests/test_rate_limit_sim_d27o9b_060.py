import dataclasses
import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_060 import (
    Decision,
    SimulationReport,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [tb.request(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False, False])

    def test_denied_burst_request_reports_remaining_below_one(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        tb.request(0.0)
        tb.request(0.0)
        denied = tb.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertLess(denied.remaining, 1.0)

    def test_sliding_window_absorbs_burst_up_to_limit(self):
        sw = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [sw.request(1.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False, False])

    def test_initial_tokens_limit_burst(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=2)
        self.assertEqual([tb.request(0.0).allowed for _ in range(3)], [True, True, False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self):
        tb = TokenBucket(rate_per_s=0.1, capacity=10, initial_tokens=0)
        self.assertFalse(tb.request(0.0).allowed)  # anchors the refill clock
        # Ten refills of 0.1 tokens each (one per second at rate 0.1/s).
        self.assertFalse(tb.request(9.999).allowed)
        self.assertTrue(tb.request(10.0).allowed)

    def test_rate_0_1_refill_is_exact_over_many_steps(self):
        tb = TokenBucket(rate_per_s=0.1, capacity=100, initial_tokens=0)
        tb.request(0.0)  # anchors the refill clock
        for i in range(1, 11):
            decision = tb.request(float(i))
            if i < 10:
                self.assertFalse(decision.allowed, i)
            else:
                self.assertTrue(decision.allowed)

    def test_rate_0_3_refill_admits_at_exact_boundary(self):
        tb = TokenBucket(rate_per_s=0.3, capacity=1, initial_tokens=0)
        tb.request(0.0)
        self.assertFalse(tb.request(3.0).allowed)  # 0.9 tokens
        self.assertTrue(tb.request(10.0 / 3.0 + 3.0).allowed)

    def test_rate_1_1_refill_is_exact(self):
        tb = TokenBucket(rate_per_s=1.1, capacity=1, initial_tokens=0)
        tb.request(0.0)
        self.assertTrue(tb.request(1.0 / 1.1).allowed)

    def test_refill_caps_at_capacity(self):
        tb = TokenBucket(rate_per_s=10.0, capacity=3)
        tb.request(0.0)
        tb.request(0.0)
        tb.request(0.0)
        d = tb.request(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 2.0)

    def test_large_timestamps_do_not_lose_refill(self):
        base = 1.7e9 + 0.3
        tb = TokenBucket(rate_per_s=0.3, capacity=1, initial_tokens=0)
        denied = tb.request(base)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 3.0)
        self.assertTrue(tb.request(base + denied.retry_after_s).allowed)

    def test_sliding_window_exact_rollover_at_large_timestamp(self):
        base = 1_000_000_000.0
        sw = SlidingWindowCounter(limit=2, window_s=0.3)
        self.assertTrue(sw.request(base).allowed)
        self.assertTrue(sw.request(base).allowed)
        self.assertFalse(sw.request(base).allowed)
        # base+0.3 is one window later: previous count (2) still overlaps 1/2.
        self.assertFalse(sw.request(base + 0.3).allowed)
        self.assertTrue(sw.request(base + 0.6).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_reports_zero_wait(self):
        tb = TokenBucket(rate_per_s=5.0, capacity=1)
        tb.request(0.0)
        denied = tb.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_after_is_exact_wait_for_one_token(self):
        tb = TokenBucket(rate_per_s=4.0, capacity=1)
        tb.request(0.0)
        denied = tb.request(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=9)

    def test_request_after_exactly_retry_after_is_admitted(self):
        for rate in (0.3, 1.1, 0.7, 3.0):
            for now in (0.0, 12.5, 1.7e9 + 0.1):
                tb = TokenBucket(rate_per_s=rate, capacity=1, initial_tokens=0)
                denied = tb.request(now)
                self.assertFalse(denied.allowed)
                self.assertTrue(
                    tb.request(now + denied.retry_after_s).allowed,
                    (rate, now, denied.retry_after_s),
                )

    def test_sliding_window_retry_after_admits_at_retry_time(self):
        for now in (0.0, 1.0e9 + 0.2):
            sw = SlidingWindowCounter(limit=3, window_s=1.0)
            for _ in range(3):
                sw.request(now)
            denied = sw.request(now)
            self.assertFalse(denied.allowed)
            self.assertGreater(denied.retry_after_s, 0.0)
            self.assertTrue(sw.request(now + denied.retry_after_s).allowed)

    def test_sliding_window_retry_is_linear_decay_inside_window(self):
        # limit 4, window 10s. Previous window admits 4 at t=0..9; at t=10 the
        # previous count is 4 and current 0: load = 4*(1-x). Admission needs
        # load <= 3, so the earliest admit is x = 0.25 -> t = 12.5.
        sw = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            sw.request(0.0)
        denied = sw.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5, places=9)
        self.assertTrue(sw.request(12.5).allowed)

    def test_sliding_window_previous_window_overlap_weighting(self):
        # 2 admitted at t=0 (window 0). At t=15 (x=0.5): load = 2*0.5 + 0 = 1.
        sw = SlidingWindowCounter(limit=2, window_s=10.0)
        sw.request(0.0)
        sw.request(0.0)
        first = sw.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(sw.request(15.0).allowed)


class TestDecisionAndStats(unittest.TestCase):
    def test_simulate_returns_per_request_decisions(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        report = tb.simulate([0.0, 0.0, 0.0, 1.0])
        self.assertIsInstance(report, SimulationReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertEqual(report.decisions[0].retry_after_s, 0.0)
        self.assertGreater(report.decisions[2].retry_after_s, 0.0)

    def test_aggregate_rejection_stats(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        report = tb.simulate([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(
            report.stats,
            SimulationStats(
                total=4,
                allowed=2,
                rejected=2,
                rejection_rate=0.5,
                max_retry_after_s=report.stats.max_retry_after_s,
            ),
        )
        self.assertGreater(report.stats.max_retry_after_s, 0.0)

    def test_empty_trace_has_zero_stats(self):
        report = SlidingWindowCounter(limit=1, window_s=1.0).simulate([])
        self.assertEqual(report.stats.total, 0)
        self.assertEqual(report.stats.rejection_rate, 0.0)
        self.assertEqual(report.decisions, ())

    def test_bursty_sliding_window_trace_stats(self):
        sw = SlidingWindowCounter(limit=5, window_s=1.0)
        trace = [0.0] * 8 + [0.5] * 2 + [2.0] * 3
        report = sw.simulate(trace)
        self.assertEqual(report.stats.total, 13)
        self.assertEqual(report.stats.allowed + report.stats.rejected, 13)
        # First burst at t=0 admits 5 of 8; later requests stay denied because
        # the current window already holds 5 and the previous one is empty.
        self.assertEqual([d.allowed for d in report.decisions[:8]], [True] * 5 + [False] * 3)
        self.assertFalse(report.decisions[8].allowed)

    def test_decision_is_frozen(self):
        d = Decision(timestamp=0.0, allowed=True, retry_after_s=0.0, remaining=0.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            d.allowed = False  # type: ignore[misc]

    def test_retry_after_is_finite(self):
        tb = TokenBucket(rate_per_s=1e-6, capacity=1, initial_tokens=0)
        d = tb.request(0.0)
        self.assertTrue(math.isfinite(d.retry_after_s))


class TestInvalidParameters(unittest.TestCase):
    def test_nonpositive_rate_rejected(self):
        for rate in (0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_nonpositive_capacity_rejected(self):
        for cap in (0, -3):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=cap)

    def test_capacity_below_one_token_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_nonfinite_parameters_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_bool_and_string_parameters_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1", capacity=1)

    def test_invalid_initial_tokens_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=-1)

    def test_sliding_window_invalid_limit_and_window(self):
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0.5, window_s=1.0)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_in_request_rejected(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1)
        tb.request(5.0)
        with self.assertRaises(ValueError):
            tb.request(4.0)

    def test_decreasing_timestamp_in_trace_rejected(self):
        sw = SlidingWindowCounter(limit=5, window_s=1.0)
        with self.assertRaises(ValueError):
            sw.simulate([0.0, 2.0, 1.0])

    def test_invalid_trace_leaves_limiter_untouched(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            tb.simulate([0.0, 0.0, -1.0])
        self.assertTrue(tb.request(0.0).allowed)

    def test_trace_started_before_previous_request_rejected(self):
        sw = SlidingWindowCounter(limit=5, window_s=1.0)
        sw.request(3.0)
        with self.assertRaises(ValueError):
            sw.simulate([2.0])

    def test_nonfinite_timestamp_rejected(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1)
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                tb.request(bad)
            with self.assertRaises(ValueError):
                tb.simulate([bad])

    def test_equal_timestamps_allowed(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        report = tb.simulate([1.0, 1.0])
        self.assertEqual(report.stats.allowed, 2)


if __name__ == "__main__":
    unittest.main()
