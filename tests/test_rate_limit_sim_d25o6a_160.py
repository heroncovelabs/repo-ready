import unittest

from repo_ready.rate_limit_sim_d25o6a_160 import (
    Decision,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class BurstAbsorptionTests(unittest.TestCase):
    def test_full_bucket_absorbs_capacity_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.try_request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_burst_respects_capacity_after_idle_time(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        for _ in range(3):
            bucket.try_request(0.0)
        # A long idle period refills only up to capacity, not beyond it.
        decisions = [bucket.try_request(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_sliding_window_absorbs_limit_burst_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.try_request(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_allowed_decision_has_zero_retry_and_remaining_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        first = bucket.try_request(0.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 1.0))
        second = bucket.try_request(0.0)
        self.assertEqual(second, Decision(0.0, True, 0.0, 0.0))


class RefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(bucket.try_request(0.0).allowed)
        for step in range(1, 11):
            decision = bucket.try_request(step * 0.1)
            if step < 10:
                self.assertFalse(decision.allowed)
        self.assertTrue(decision.allowed)

    def test_ten_refills_of_point_one_via_repeated_addition(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=10)
        for _ in range(10):
            bucket.try_request(0.0)
        t = 0.0
        for _ in range(10):
            t += 0.1
        # Repeated float addition drifts to 0.9999999999999999 seconds.
        self.assertTrue(bucket.try_request(t).allowed)

    def test_refill_is_proportional_to_elapsed_time(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=10)
        for _ in range(10):
            bucket.try_request(0.0)
        self.assertAlmostEqual(bucket.try_request(4.0).remaining, 1.0, places=12)

    def test_refill_precision_at_rate_point_three(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.try_request(0.0)
        decision = bucket.try_request(0.0)
        self.assertFalse(decision.allowed)
        self.assertTrue(bucket.try_request(decision.retry_after_s).allowed)

    def test_refill_precision_at_rate_point_one_plus_ten(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1)
        bucket.try_request(0.0)
        decision = bucket.try_request(0.0)
        self.assertTrue(bucket.try_request(decision.retry_after_s).allowed)

    def test_refill_precision_at_large_timestamp(self) -> None:
        start = 1.7e9
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, start_s=start)
        bucket.try_request(start)
        decision = bucket.try_request(start)
        self.assertFalse(decision.allowed)
        self.assertTrue(bucket.try_request(start + decision.retry_after_s).allowed)

    def test_tokens_never_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        self.assertEqual(bucket.try_request(1e6).remaining, 2.0)


class RetryAfterTests(unittest.TestCase):
    def test_denied_request_never_gets_zero_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=1000.0, capacity=1)
        bucket.try_request(0.0)
        decision = bucket.try_request(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.try_request(0.0)
        bucket.try_request(0.0)
        decision = bucket.try_request(0.0)
        self.assertAlmostEqual(decision.retry_after_s, 0.25, places=12)

    def test_request_after_retry_after_is_admitted_for_many_rates(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.0, 9.9):
            for start in (0.0, 1.0, 1e9 + 0.3, 1.7e9):
                bucket = TokenBucket(rate_per_s=rate, capacity=1, start_s=start)
                bucket.try_request(start)
                denied = bucket.try_request(start)
                with self.subTest(rate=rate, start=start):
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(bucket.try_request(start + denied.retry_after_s).allowed)

    def test_sliding_window_retry_after_admits_at_exact_time(self) -> None:
        for limit, window in ((3, 1.0), (2, 0.3), (5, 1.1)):
            for start in (0.0, 1e9 + 0.3):
                counter = SlidingWindowCounter(limit=limit, window_s=window)
                for _ in range(limit):
                    counter.try_request(start)
                denied = counter.try_request(start)
                with self.subTest(limit=limit, window=window, start=start):
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(
                        counter.try_request(start + denied.retry_after_s).allowed
                    )

    def test_sliding_window_retry_waits_for_previous_window_to_decay(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.try_request(0.0)
        # Next window: previous=4 decays by 1 - t/10, need 4*(1-t/10) <= 3 -> t >= 2.5
        decision = counter.try_request(10.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 2.5, places=9)

    def test_sliding_window_retry_when_current_window_is_full(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_request(0.0)
        counter.try_request(0.0)
        decision = counter.try_request(0.5)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)
        self.assertTrue(counter.try_request(0.5 + decision.retry_after_s).allowed)


class SlidingWindowEstimateTests(unittest.TestCase):
    def test_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            counter.try_request(1.0)  # window 0
        # At t=15 (half into window 1): estimate = 8*0.5 + 0 = 4, so 6 more fit.
        allowed = [counter.try_request(15.0).allowed for _ in range(7)]
        self.assertEqual(allowed, [True] * 6 + [False])

    def test_fixed_window_boundary_resets_previous_after_gap(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_request(0.0)
        counter.try_request(0.0)
        # Two full windows later, nothing carries over.
        self.assertTrue(counter.try_request(2.5).allowed)
        self.assertTrue(counter.try_request(2.5).allowed)

    def test_window_boundary_on_inexact_float_ratio(self) -> None:
        # 0.3 / 0.1 is 2.9999999999999996; the boundary must still be window 3.
        counter = SlidingWindowCounter(limit=1, window_s=0.1)
        self.assertTrue(counter.try_request(0.0).allowed)
        self.assertFalse(counter.try_request(0.05).allowed)
        self.assertTrue(counter.try_request(0.3).allowed)

    def test_remaining_reports_limit_minus_estimate(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=2.0)
        self.assertEqual(counter.try_request(0.0).remaining, 4.0)
        self.assertEqual(counter.try_request(0.0).remaining, 3.0)


class TraceSimulationTests(unittest.TestCase):
    def test_bursty_trace_reports_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        report = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, False, True, False],
        )
        self.assertEqual(report.stats, RejectionStats(6, 3, 3))
        self.assertAlmostEqual(report.stats.rejection_rate, 0.5)
        self.assertEqual(report.decisions[2].time_s, 0.0)
        self.assertGreater(report.decisions[2].retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate_trace(TokenBucket(1.0, 1), [])
        self.assertEqual(report.stats, RejectionStats(0, 0, 0))
        self.assertEqual(report.stats.rejection_rate, 0.0)
        self.assertEqual(report.decisions, ())

    def test_simulate_accepts_sliding_window(self) -> None:
        report = simulate_trace(SlidingWindowCounter(2, 1.0), [0.0, 0.1, 0.2, 1.5])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])

    def test_trace_rejects_decreasing_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 5), [0.0, 2.0, 1.0])

    def test_trace_rejects_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 5), [0.0, float("nan")])

    def test_trace_rejects_negative_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 5), [-1.0])


class MonotonicInputTests(unittest.TestCase):
    def test_token_bucket_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(1.0, 5)
        bucket.try_request(5.0)
        with self.assertRaises(ValueError):
            bucket.try_request(4.9)

    def test_sliding_window_rejects_time_going_backwards(self) -> None:
        counter = SlidingWindowCounter(5, 1.0)
        counter.try_request(5.0)
        with self.assertRaises(ValueError):
            counter.try_request(4.9)

    def test_rejected_backwards_request_does_not_change_state(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.try_request(5.0)
        with self.assertRaises(ValueError):
            bucket.try_request(4.0)
        self.assertFalse(bucket.try_request(5.0).allowed)


class InvalidParameterTests(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("inf"), float("nan")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_token_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1)

    def test_token_bucket_rejects_negative_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1, start_s=-1.0)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (2.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_request_with_non_finite_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1).try_request(float("inf"))
        with self.assertRaises(ValueError):
            SlidingWindowCounter(1, 1.0).try_request(float("nan"))


if __name__ == "__main__":
    unittest.main()
