import math
import unittest
from fractions import Fraction

from repo_ready.rate_limit_sim_d25o6a_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_starts_full_and_absorbs_capacity_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_burst_denial_reports_retry_and_zero_remaining(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after_s, 0.5)

    def test_sliding_window_admits_up_to_limit_in_one_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        allowed = [window.request(0.0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_simulate_burst_trace_reports_rejection_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        report = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 3.0])
        self.assertEqual(report.requests, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_simulate_reports_per_request_remaining_and_costs(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4.0)
        report = simulate(bucket, [(0.0, 3.0), (0.0, 2.0)])
        self.assertTrue(report.decisions[0].allowed)
        self.assertEqual(report.decisions[0].remaining, 1.0)
        self.assertFalse(report.decisions[1].allowed)
        self.assertEqual(report.decisions[1].cost, 2.0)
        self.assertEqual(report.decisions[1].retry_after_s, 1.0)

    def test_simulate_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual((report.requests, report.denied, report.rejection_rate), (0, 0, 0.0))


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0)
        for k in range(1, 10):
            self.assertFalse(bucket.request(round(k * 0.1, 1), cost=1.0).allowed)
        decision = bucket.request(1.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_clock_starts_at_start_s_not_first_request(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0, start_s=10.0)
        self.assertTrue(bucket.request(11.0).allowed)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start_s=math.nan)
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.request(9.0)

    def test_refill_accumulates_exactly_at_rate_point_three(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=10.0, initial_tokens=0.0)
        decision = bucket.request(10.0, cost=3.0)  # exactly 10 * 0.3 tokens
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)
        self.assertFalse(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=5.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        decision = bucket.request(1000.0, cost=2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)
        self.assertFalse(bucket.request(1000.0).allowed)

    def test_partial_refill_leaves_fractional_tokens(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=4.0)
        bucket.request(0.0, cost=4.0)
        decision = bucket.request(3.0, cost=2.0)  # 1.5 tokens refilled
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 1.5)


class TestRetryAfter(unittest.TestCase):
    def test_retry_after_is_never_zero_for_denied_requests(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1.0)
        bucket.request(0.0)
        for t in (0.0, 0.1, 0.2, 0.3):
            decision = bucket.request(t)
            self.assertFalse(decision.allowed)
            self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_admits_at_exact_boundary_rate_point_three(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_admits_at_exact_boundary_rate_one_point_one(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s).allowed)

    def test_retry_after_admits_at_large_timestamp(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        t0 = 1.0e9 + 0.1
        bucket.request(t0)
        denied = bucket.request(t0 + 0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(t0 + 0.5 + denied.retry_after_s).allowed)

    def test_retry_after_is_never_shorter_than_exact_wait(self) -> None:
        # Nearest-float rounding of the wait can fall short of the exact value;
        # the returned retry must round up so it never undershoots.
        for rate in (0.3, 1.1, 0.7):
            for k in range(1, 40):
                t = k * 0.1
                if Fraction(repr(t)) * Fraction(repr(rate)) >= 1:
                    continue  # bucket has refilled a whole token; request is admitted
                bucket = TokenBucket(rate=rate, capacity=1.0)
                bucket.request(0.0)
                denied = bucket.request(t)
                self.assertFalse(denied.allowed)
                exact_wait = (1 - Fraction(repr(t)) * Fraction(repr(rate))) / Fraction(repr(rate))
                self.assertGreaterEqual(Fraction(denied.retry_after_s), exact_wait)

    def test_retry_after_boundary_admits_for_rate_sweep(self) -> None:
        for rate in (0.3, 1.1, 0.7):
            for k in range(1, 40):
                t = k * 0.1
                if Fraction(repr(t)) * Fraction(repr(rate)) >= 1:
                    continue  # bucket has refilled a whole token; request is admitted
                bucket = TokenBucket(rate=rate, capacity=1.0)
                bucket.request(0.0)
                denied = bucket.request(t)
                self.assertTrue(bucket.request(t + denied.retry_after_s).allowed, (rate, t))

    def test_retry_after_value_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0, initial_tokens=0.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.25)

    def test_retry_after_for_cost_greater_than_available(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0, initial_tokens=1.0)
        decision = bucket.request(0.0, cost=4.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 1.5)

    def test_sliding_window_retry_points_at_roll_off(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.request(0.0)
        window.request(0.0)
        denied = window.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.request(0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admits_across_window_boundary(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(0.9)
        denied = window.request(0.95)
        self.assertFalse(denied.allowed)
        self.assertTrue(window.request(0.95 + denied.retry_after_s).allowed)

    def test_sliding_window_overlap_weights_previous_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            window.request(t)
        # previous=3, at t=1.5 overlap is 0.5 -> estimate 1.5, room for one more.
        self.assertTrue(window.request(1.5).allowed)
        self.assertFalse(window.request(1.5).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_previous_window_count_decays_linearly(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in (0.0, 0.0, 0.0, 0.0):
            window.request(t)
        # At t=1.25 the previous window overlaps 0.75, so the estimate is 4 * 0.75 = 3.
        self.assertTrue(window.request(1.25).allowed)
        self.assertFalse(window.request(1.25).allowed)

    def test_remaining_reports_admissions_left(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=2.0)
        self.assertEqual(window.request(0.0).remaining, 2.0)
        self.assertEqual(window.request(0.5).remaining, 1.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_non_finite_parameters(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=value)

    def test_token_bucket_rejects_bool_and_string_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate="1", capacity=1.0)

    def test_initial_tokens_must_be_within_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=-0.1)

    def test_cost_must_be_positive_and_within_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=-1.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_sliding_window_rejects_invalid_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window_s in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_sliding_window_rejects_weighted_cost(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(0.0, cost=2.0)

    def test_non_finite_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for ts in (math.nan, math.inf):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.request(ts)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(math.nan)

    def test_rejected_request_does_not_change_state(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.request(0.0)
        with self.assertRaises(ValueError):
            bucket.request(0.5, cost=5.0)
        self.assertFalse(bucket.request(0.5).allowed)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_raises_for_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_decreasing_timestamp_raises_for_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.request(5.0)
        with self.assertRaises(ValueError):
            window.request(4.9)

    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertTrue(bucket.request(1.0).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_simulate_rejects_non_monotonic_trace_before_running(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed because validation happens before replay.
        self.assertTrue(bucket.request(2.0).allowed)

    def test_simulate_rejects_malformed_items_and_limiter(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [(0.0, 1.0, 2.0)])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [(0.0, -1.0)])
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
