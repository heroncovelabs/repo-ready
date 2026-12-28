import math
import unittest

from repo_ready.rate_limit_sim_d27n2_150 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_admits_capacity_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        result = simulate(bucket, [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False])

    def test_burst_is_limited_to_capacity_not_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.allowed, 3)

    def test_bucket_refills_after_burst_drains(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, True])

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        simulate(bucket, [0.0, 0.0])
        result = simulate(bucket, [1000.0] * 3)
        self.assertEqual(result.stats.allowed, 2)

    def test_sliding_window_admits_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        result = simulate(counter, [0.0] * 5)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 1)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        simulate(bucket, [0.0])
        ticks = [round(0.1 * i, 1) for i in range(1, 11)]
        result = simulate(bucket, ticks)
        self.assertTrue(result.decisions[-1].allowed)

    def test_ten_accumulated_point_one_ticks_give_one_token(self) -> None:
        # Repeated addition of 0.1 lands on 0.9999999999999999, not 1.0.
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        simulate(bucket, [0.0])
        ticks = []
        now = 0.0
        for _ in range(10):
            now += 0.1
            ticks.append(now)
        result = simulate(bucket, ticks)
        self.assertEqual([d.allowed for d in result.decisions], [False] * 9 + [True])

    def test_ten_refills_of_point_one_not_admitted_before_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        simulate(bucket, [0.0])
        result = simulate(bucket, [0.1 * i for i in range(1, 10)])
        self.assertFalse(any(d.allowed for d in result.decisions))

    def test_rate_point_three_refill_admits_at_exact_boundary(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        simulate(bucket, [0.0])
        result = simulate(bucket, [1.0 / 0.3])
        self.assertTrue(result.decisions[0].allowed)

    def test_rate_one_point_one_refill_admits_at_exact_boundary(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1)
        simulate(bucket, [0.0])
        result = simulate(bucket, [1.0 / 1.1])
        self.assertTrue(result.decisions[0].allowed)

    def test_large_timestamp_refill_is_precise(self) -> None:
        base = 1.7e9
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        simulate(bucket, [base])
        denied = simulate(bucket, [base + 0.5])
        self.assertFalse(denied.decisions[0].allowed)
        retry = denied.decisions[0].retry_after_s
        admitted = simulate(bucket, [base + 0.5 + retry])
        self.assertTrue(admitted.decisions[0].allowed)

    def test_sliding_window_exact_retry_admits_at_rate_point_three(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        simulate(counter, [0.0, 0.0, 0.0])
        denied = simulate(counter, [1.1])
        self.assertFalse(denied.decisions[0].allowed)
        retry = denied.decisions[0].retry_after_s
        admitted = simulate(counter, [1.1 + retry])
        self.assertTrue(admitted.decisions[0].allowed)

    def test_tokens_remaining_match_refill_arithmetic(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=10)
        result = simulate(bucket, [0.0, 0.0, 2.0])
        self.assertAlmostEqual(result.decisions[-1].remaining, 8.0, places=9)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        result = simulate(bucket, [0.0, 0.0])
        self.assertFalse(result.decisions[1].allowed)
        self.assertGreater(result.decisions[1].retry_after_s, 0.0)

    def test_token_bucket_retry_equals_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        result = simulate(bucket, [0.0, 0.1])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 0.4, places=9)

    def test_token_bucket_allowed_request_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0])
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_token_bucket_retry_admits_request(self) -> None:
        bucket = TokenBucket(rate_per_s=0.7, capacity=1)
        simulate(bucket, [0.0])
        denied = simulate(bucket, [0.2])
        retry = denied.decisions[0].retry_after_s
        self.assertTrue(simulate(bucket, [0.2 + retry]).decisions[0].allowed)

    def test_sliding_window_retry_is_positive_when_denied(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(counter, [0.0, 1.0, 2.0])
        self.assertFalse(result.decisions[2].allowed)
        self.assertGreater(result.decisions[2].retry_after_s, 0.0)

    def test_sliding_window_retry_within_window_decays_estimate(self) -> None:
        # previous window: 4 admitted at t=0.5; current window starts at 10.
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(counter, [0.5, 0.5, 0.5, 0.5])
        denied = simulate(counter, [10.0])
        self.assertFalse(denied.decisions[0].allowed)
        # estimate = 4 * (1 - f) + 0 must be <= 3 -> f >= 0.25 -> t >= 12.5
        self.assertAlmostEqual(denied.decisions[0].retry_after_s, 2.5, places=9)
        self.assertTrue(simulate(counter, [12.5]).decisions[0].allowed)

    def test_sliding_window_retry_rolls_to_next_window(self) -> None:
        # Current window already at limit; nothing previous to decay.
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(counter, [10.0, 10.0])
        denied = simulate(counter, [11.0])
        self.assertFalse(denied.decisions[0].allowed)
        self.assertAlmostEqual(denied.decisions[0].retry_after_s, 19.0, places=9)
        self.assertTrue(simulate(counter, [30.0]).decisions[0].allowed)

    def test_sliding_window_retry_at_large_timestamp_admits(self) -> None:
        base = 1.7e9
        counter = SlidingWindowCounter(limit=2, window_s=60.0)
        simulate(counter, [base, base])
        denied = simulate(counter, [base + 1.0])
        self.assertFalse(denied.decisions[0].allowed)
        retry = denied.decisions[0].retry_after_s
        self.assertGreater(retry, 0.0)
        self.assertTrue(simulate(counter, [base + 1.0 + retry]).decisions[0].allowed)


class TestSimulationStats(unittest.TestCase):
    def test_stats_count_allowed_and_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_decisions_report_timestamps(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [0.0, 0.5])
        self.assertEqual([d.timestamp_s for d in result.decisions], [0.0, 0.5])

    def test_sliding_window_remaining_reports_headroom(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        result = simulate(counter, [0.0, 0.0])
        self.assertAlmostEqual(result.decisions[-1].remaining, 3.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.0, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [1.0, 0.5])

    def test_non_monotonic_trace_leaves_state_untouched(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 1.0)
        self.assertTrue(simulate(bucket, [0.0]).decisions[0].allowed)

    def test_trace_before_previous_run_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(counter, [5.0])
        with self.assertRaises(ValueError):
            simulate(counter, [4.0])

    def test_non_finite_timestamp_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [value])

    def test_bool_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [True])

    def test_wrong_limiter_type_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
