import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_174 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketBurstTests(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.try_request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_burst_absorption_is_per_request_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10)
        self.assertTrue(bucket.try_request(0.0, cost=4).allowed)
        self.assertTrue(bucket.try_request(0.0, cost=4).allowed)
        self.assertFalse(bucket.try_request(0.0, cost=4).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=3)
        bucket.try_request(0.0)
        self.assertEqual(bucket.tokens_at(1000.0), 3.0)

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        self.assertEqual(bucket.try_request(0.0).remaining_tokens, 2.0)
        self.assertEqual(bucket.try_request(0.0).remaining_tokens, 1.0)
        denied = bucket.try_request(0.0, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining_tokens, 1.0)


class TokenBucketRefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, initial_tokens=0.0)
        t = 0.0
        for _ in range(10):
            t += 0.1
            self.assertGreaterEqual(bucket.tokens_at(t), 0.0)
        self.assertEqual(bucket.tokens_at(t), 1.0)
        self.assertTrue(bucket.try_request(t).allowed)

    def test_point_one_refills_accumulate_without_drift_to_denial(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=1, initial_tokens=0.0)
        for i in range(1, 11):
            decision = bucket.try_request(i * 0.1)
        self.assertTrue(decision.allowed)

    def test_rate_point_three_exact_refill_admitted(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, initial_tokens=0.0)
        self.assertFalse(bucket.try_request(0.0).allowed)
        self.assertTrue(bucket.try_request(1.0 / 0.3).allowed)

    def test_rate_one_point_one_exact_refill_admitted(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=2, initial_tokens=0.0)
        bucket.try_request(0.0)
        self.assertTrue(bucket.try_request(2.0 / 1.1).allowed)

    def test_large_timestamps_refill_precisely(self) -> None:
        start = 1.7e9
        bucket = TokenBucket(rate=0.3, capacity=1, initial_tokens=0.0, start_time=start)
        self.assertFalse(bucket.try_request(start + 1.0).allowed)
        self.assertTrue(bucket.try_request(start + 1.0 + 1.0 / 0.3).allowed)

    def test_very_large_timestamps_refill_precisely(self) -> None:
        start = 1.0e12
        bucket = TokenBucket(rate=1.1, capacity=4, initial_tokens=0.0, start_time=start)
        bucket.try_request(start + 0.5)
        self.assertTrue(bucket.try_request(start + 0.5 + 3.0 / 1.1).allowed)

    def test_idle_time_does_not_bank_tokens_beyond_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3, initial_tokens=0.0)
        self.assertTrue(bucket.try_request(1000.0, cost=3.0).allowed)
        self.assertFalse(bucket.try_request(1000.0).allowed)

    def test_refill_does_not_admit_before_quota_exists(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial_tokens=0.0)
        self.assertFalse(bucket.try_request(0.5).allowed)


class TokenBucketRetryAfterTests(unittest.TestCase):
    def test_denied_request_never_gets_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1000.0, capacity=1, initial_tokens=0.0)
        decision = bucket.try_request(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_retry_after_equals_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4, initial_tokens=0.0)
        decision = bucket.try_request(0.0, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5)

    def test_retry_after_then_retry_is_admitted(self) -> None:
        for rate in (0.3, 1.1, 7.0):
            bucket = TokenBucket(rate=rate, capacity=2, initial_tokens=0.0)
            bucket.try_request(0.0, cost=2.0)
            denied = bucket.try_request(0.0)
            self.assertFalse(denied.allowed)
            retry_at = 0.0 + denied.retry_after_s
            self.assertTrue(bucket.try_request(retry_at).allowed, rate)

    def test_retry_after_admitted_at_large_timestamp(self) -> None:
        start = 1.7e9 + 0.123
        bucket = TokenBucket(rate=0.3, capacity=1, start_time=start, initial_tokens=0.0)
        denied = bucket.try_request(start + 0.01)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_request(start + 0.01 + denied.retry_after_s).allowed)

    def test_token_retry_after_is_earliest_admission(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, initial_tokens=0.0)
        denied = bucket.try_request(0.0)
        early = TokenBucket(rate=0.3, capacity=1, initial_tokens=0.0)
        self.assertFalse(early.try_request(denied.retry_after_s * 0.999).allowed)

    def test_denied_decision_fields(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, initial_tokens=0.0)
        decision = bucket.try_request(0.25)
        self.assertIsInstance(decision, Decision)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.75)
        self.assertEqual(decision.remaining_tokens, 0.25)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertEqual(bucket.try_request(0.0).retry_after_s, 0.0)


class SlidingWindowTests(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        verdicts = [counter.try_request(0.0).allowed for _ in range(4)]
        self.assertEqual(verdicts, [True, True, True, False])

    def test_previous_window_weight_decays_across_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.try_request(9.0)
        # Halfway into the next window, previous count contributes 4 * 0.5 = 2.
        self.assertEqual(counter.remaining_at(15.0), 2.0)
        self.assertTrue(counter.try_request(15.0).allowed)
        self.assertTrue(counter.try_request(15.0).allowed)
        self.assertFalse(counter.try_request(15.0).allowed)

    def test_count_resets_after_two_windows(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_request(0.0)
        counter.try_request(0.0)
        self.assertTrue(counter.try_request(20.0).allowed)

    def test_retry_after_positive_and_admits_on_return(self) -> None:
        for limit, window in ((3, 10.0), (1.1, 0.3), (5, 1.0)):
            counter = SlidingWindowCounter(limit=limit, window_s=window)
            for _ in range(int(limit)):
                counter.try_request(0.0)
            denied = counter.try_request(0.0)
            self.assertFalse(denied.allowed)
            self.assertGreater(denied.retry_after_s, 0.0)
            self.assertTrue(counter.try_request(denied.retry_after_s).allowed)

    def test_retry_after_crosses_window_boundary(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_request(9.0)
        counter.try_request(9.5)
        denied = counter.try_request(9.9)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_request(9.9 + denied.retry_after_s).allowed)

    def test_retry_after_admitted_at_large_timestamp(self) -> None:
        start = 1.7e9
        counter = SlidingWindowCounter(limit=2, window_s=60.0, start_time=start)
        counter.try_request(start + 1.0)
        counter.try_request(start + 2.0)
        denied = counter.try_request(start + 3.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_request(start + 3.0 + denied.retry_after_s).allowed)

    def test_window_retry_after_is_earliest_admission(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.try_request(9.0)
        # At t=11 the previous window weighs 4 * 0.9 = 3.6, so one more unit
        # needs the weight down to 3: 0.25 of the window, i.e. t=12.5.
        denied = counter.try_request(11.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        early = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            early.try_request(9.0)
        self.assertFalse(early.try_request(11.0 + denied.retry_after_s * 0.999).allowed)
        self.assertTrue(early.try_request(11.0 + denied.retry_after_s * 1.001).allowed)

    def test_fractional_rate_limit_retry_admitted(self) -> None:
        counter = SlidingWindowCounter(limit=0.3, window_s=1.0)
        self.assertTrue(counter.try_request(0.0, cost=0.3).allowed)
        denied = counter.try_request(0.0, cost=0.3)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_request(denied.retry_after_s, cost=0.3).allowed)

    def test_cost_above_limit_fails_closed(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.try_request(0.0, cost=3.0)


class SimulateTests(unittest.TestCase):
    def test_bursty_trace_returns_per_request_decisions(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, False])
        self.assertEqual(result.decisions[2].retry_after_s, 1.0)
        self.assertEqual(result.decisions[3].remaining_tokens, 0.0)

    def test_tuple_items_carry_costs(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        result = simulate(bucket, [(0.0, 3.0), (0.0, 3.0)])
        self.assertEqual([d.cost for d in result.decisions], [3.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False])

    def test_aggregate_rejection_stats(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(counter, [0.0, 0.0, 0.0, 0.0])
        stats = result.stats
        self.assertEqual((stats.total, stats.allowed, stats.denied), (4, 2, 2))
        self.assertEqual(stats.rejection_rate, 0.5)

    def test_empty_trace_has_zero_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_trace_with_decreasing_timestamps_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 0.5])

    def test_trace_with_non_finite_timestamp_fails_closed(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1.0, capacity=5), [0.0, bad])

    def test_limiter_rejects_backwards_timestamp_directly(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        bucket.try_request(2.0)
        with self.assertRaises(ValueError):
            bucket.try_request(1.0)
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_request(2.0)
        with self.assertRaises(ValueError):
            counter.try_request(1.0)

    def test_bad_trace_item_shape_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5), [(0.0, 1.0, 2.0)])


class InvalidParameterTests(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2, math.nan, math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_bad_initial_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=-0.5)

    def test_token_bucket_rejects_non_finite_start_time(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start_time=math.nan)

    def test_sliding_window_rejects_non_positive_limit_or_window(self) -> None:
        for limit, window in ((0, 1.0), (-1, 1.0), (1, 0.0), (1, -2.0), (math.inf, 1.0), (1, math.nan)):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window)

    def test_non_numeric_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate="1", capacity=1)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=None, window_s=1.0)

    def test_invalid_request_cost_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for cost in (0.0, -1.0, math.nan, 3.0):
            with self.assertRaises(ValueError):
                bucket.try_request(0.0, cost=cost)

    def test_invalid_request_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for ts in (math.nan, math.inf, True, "0"):
            with self.assertRaises(ValueError):
                bucket.try_request(ts)


if __name__ == "__main__":
    unittest.main()
