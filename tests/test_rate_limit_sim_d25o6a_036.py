import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_036 import (
    Decision,
    RateLimitStats,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        self.assertFalse(bucket.try_acquire(0.9).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_bucket_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_weighted_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0)
        self.assertTrue(bucket.try_acquire(0.0, cost=3.0).allowed)
        denied = bucket.try_acquire(0.0, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 1.0)

    def test_decision_reports_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        decision = bucket.try_acquire(3.25)
        self.assertIsInstance(decision, Decision)
        self.assertEqual(decision.timestamp_s, 3.25)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        for k in range(1, 10):
            self.assertFalse(bucket.try_acquire(round(0.1 * k, 1)).allowed, k)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_refill_at_rate_0_3_admits_at_three_and_a_third_seconds(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(3.33).allowed)
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_refill_is_exact_for_rate_0_3_over_ten_seconds(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=3.0)
        for _ in range(3):
            bucket.try_acquire(0.0)
        # Exactly 3.0 tokens refill in 10 s (float 0.3 * 10 is not exactly 3).
        self.assertEqual([bucket.try_acquire(10.0).allowed for _ in range(3)], [True, True, True])
        self.assertFalse(bucket.try_acquire(10.0).allowed)

    def test_refill_is_exact_at_large_timestamps(self) -> None:
        start = 1.7e9 + 0.123
        bucket = TokenBucket(rate_per_s=1.1, capacity=1.0, start_s=start)
        bucket.try_acquire(start)
        self.assertTrue(bucket.try_acquire(start + 1.0 / 1.1 + 1e-9).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_retry_after_is_never_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.4999999)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.4, places=12)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_request_after_retry_after_is_admitted_for_all_rates(self) -> None:
        for rate in (0.3, 1.1, 0.7, 0.1, 3.0):
            for now in (0.0, 1e9 + 0.3, 1.7e9 + 0.123):
                with self.subTest(rate=rate, now=now):
                    bucket = TokenBucket(rate_per_s=rate, capacity=1.0, start_s=now)
                    bucket.try_acquire(now)
                    denied = bucket.try_acquire(now)
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(bucket.try_acquire(now + denied.retry_after_s).allowed)

    def test_request_just_before_retry_after_is_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        earlier = math.nextafter(denied.retry_after_s, 0.0)
        self.assertFalse(bucket.try_acquire(earlier).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_current_window_limit_denies_excess(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [sw.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_previous_window_weight_decays_linearly(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            sw.try_acquire(t)
        self.assertFalse(sw.try_acquire(10.0).allowed)
        self.assertTrue(sw.try_acquire(15.0).allowed)
        self.assertFalse(sw.try_acquire(15.0).allowed)

    def test_sliding_retry_after_admits_exactly_at_retry(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            sw.try_acquire(t)
        sw.try_acquire(15.0)
        denied = sw.try_acquire(15.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 5.0 / 3.0, places=9)
        self.assertTrue(sw.try_acquire(15.0 + denied.retry_after_s).allowed)

    def test_full_window_recovers_in_next_window(self) -> None:
        sw = SlidingWindowCounter(limit=2, window_s=1.0)
        sw.try_acquire(0.0)
        sw.try_acquire(0.0)
        denied = sw.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(sw.try_acquire(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_admits_for_fractional_rates_at_large_timestamps(self) -> None:
        for window in (0.3, 1.1):
            for now in (1e9 + 0.3, 1.7e9 + 0.123):
                with self.subTest(window=window, now=now):
                    sw = SlidingWindowCounter(limit=2, window_s=window, start_s=now)
                    sw.try_acquire(now)
                    sw.try_acquire(now)
                    denied = sw.try_acquire(now)
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(sw.try_acquire(now + denied.retry_after_s).allowed)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats_and_decisions(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), bursty_trace(0.0, 2, 4, 5.0))
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True, True, False, False])
        self.assertEqual(report.stats, RateLimitStats(total=8, allowed=4, denied=4, rejection_rate=0.5))

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.stats.rejection_rate, 0.0)

    def test_weighted_requests_in_trace(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=3.0), [(0.0, 2.0), (0.0, 2.0)])
        self.assertEqual([d.allowed for d in report.decisions], [True, False])

    def test_sliding_window_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=2, window_s=10.0), [0.0, 1.0, 2.0, 12.0, 15.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])


class TestBurstyTrace(unittest.TestCase):
    def test_bursts_are_spaced_by_gap(self) -> None:
        self.assertEqual(bursty_trace(1.0, 2, 2, 10.0, 0.5), (1.0, 1.5, 11.0, 11.5))

    def test_burst_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bursty_trace(0.0, 2, 5, 1.0, 0.5)

    def test_invalid_trace_shape_is_rejected(self) -> None:
        for kwargs in (
            {"bursts": 0, "burst_size": 1, "burst_gap_s": 1.0},
            {"bursts": 1, "burst_size": 0, "burst_gap_s": 1.0},
            {"bursts": 1.5, "burst_size": 1, "burst_gap_s": 1.0},
            {"bursts": 1, "burst_size": 1, "burst_gap_s": 0.0},
            {"bursts": 1, "burst_size": 1, "burst_gap_s": 1.0, "spacing_s": -1.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    bursty_trace(0.0, **kwargs)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_sliding_window_rejects_non_positive_limit_and_window(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0.0)

    def test_non_finite_parameters_are_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_bool_and_non_numeric_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1.0)  # type: ignore[arg-type]

    def test_invalid_cost_is_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 3.0, math.nan):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(0.0, cost=cost)
        sw = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            sw.try_acquire(0.0, cost=3.0)

    def test_non_monotonic_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        sw = SlidingWindowCounter(limit=1, window_s=1.0)
        sw.try_acquire(5.0)
        with self.assertRaises(ValueError):
            sw.try_acquire(4.0)

    def test_non_finite_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for bad in (math.nan, math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bucket.try_acquire(bad)

    def test_trace_with_decreasing_timestamp_is_rejected_before_replay(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.try_acquire(0.0).remaining, 4.0)

    def test_malformed_trace_item_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [(0.0, 1.0, 2.0)])


if __name__ == "__main__":
    unittest.main()
