import math
import unittest

from repo_ready.rate_limit_sim_d27n2_037 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=1, capacity=3)
        decisions = [bucket.allow(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_burst_denial_reports_remaining_zero(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_initial_tokens_limit_burst(self) -> None:
        bucket = TokenBucket(rate=1, capacity=5, initial_tokens=2)
        self.assertEqual(
            [bucket.allow(0.0).allowed for _ in range(3)], [True, True, False]
        )

    def test_capacity_caps_refill(self) -> None:
        bucket = TokenBucket(rate=10, capacity=2, initial_tokens=0)
        self.assertTrue(bucket.allow(100.0).allowed)
        self.assertTrue(bucket.allow(100.0).allowed)
        self.assertFalse(bucket.allow(100.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=10, initial_tokens=0, start_time=0.0)
        decision = None
        for step in range(1, 11):
            decision = bucket.allow(float(step * 10), cost=1.0)
        # 0.1 tokens/s over 10 s is exactly one token.
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_of_point_one_rate_over_ten_seconds_is_exact(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=5, initial_tokens=0)
        self.assertFalse(bucket.allow(9.0).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_exact_boundary_admitted_at_rate_point_three(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, initial_tokens=0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(denied.retry_after_s).allowed)

    def test_exact_boundary_admitted_at_rate_one_point_one_large_timestamp(self) -> None:
        start = 1e9 + 0.3
        bucket = TokenBucket(rate=1.1, capacity=1, initial_tokens=0, start_time=start)
        denied = bucket.allow(start)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_denied_request_never_waits_zero(self) -> None:
        bucket = TokenBucket(rate=1e6, capacity=1, initial_tokens=0, start_time=1e9 + 0.1)
        denied = bucket.allow(1e9 + 0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=2, capacity=4, initial_tokens=0)
        denied = bucket.allow(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.5)

    def test_retry_after_is_admissible_for_fractional_cost(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=4, initial_tokens=0, start_time=5.0)
        denied = bucket.allow(5.0, cost=1.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(5.0 + denied.retry_after_s, cost=1.1).allowed)

    def test_cost_above_capacity_is_never_admitted(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        denied = bucket.allow(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertTrue(math.isinf(denied.retry_after_s))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_fixed_window_admits_limit_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10)
        self.assertTrue(counter.allow(0.0).allowed)
        self.assertTrue(counter.allow(1.0).allowed)
        denied = counter.allow(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10)
        counter.allow(0.0)
        counter.allow(1.0)
        # At t=11 the previous count (2) overlaps 90%: estimate 1.8, +1 > 2.
        self.assertFalse(counter.allow(11.0).allowed)
        # At t=15 the estimate is 2 * 0.5 = 1, +1 <= 2.
        self.assertTrue(counter.allow(15.0).allowed)

    def test_retry_after_within_window_is_admissible(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10)
        counter.allow(0.0)
        counter.allow(1.0)
        denied = counter.allow(11.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 4.0)
        self.assertTrue(counter.allow(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window_is_admissible(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10)
        counter.allow(0.0)
        counter.allow(1.0)
        denied = counter.allow(2.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertEqual(denied.retry_after_s, 13.0)
        self.assertTrue(counter.allow(2.0 + denied.retry_after_s).allowed)

    def test_denied_request_never_waits_zero(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3)
        counter.allow(1e9)
        denied = counter.allow(1e9 + 0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.allow(1e9 + 0.1 + denied.retry_after_s).allowed)

    def test_idle_windows_reset_counts(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1)
        counter.allow(0.0)
        self.assertFalse(counter.allow(0.5).allowed)
        self.assertTrue(counter.allow(100.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.5]
        result = simulate(TokenBucket(rate=1, capacity=3), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True, False],
        )
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)
        self.assertEqual(result.decisions[3].retry_after_s, 1.0)
        self.assertEqual(result.decisions[5].retry_after_s, 0.5)

    def test_costs_are_applied_per_request(self) -> None:
        result = simulate(TokenBucket(rate=1, capacity=4), [0.0, 0.0], costs=[3, 2])
        self.assertEqual([d.allowed for d in result.decisions], [True, False])
        self.assertEqual(result.decisions[1].cost, 2.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_simulate_works_with_sliding_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=10), [0, 1, 2, 3])
        self.assertEqual(result.stats.denied, 2)


class TestInvalidParameters(unittest.TestCase):
    def test_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1, 0.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1, capacity=capacity)

    def test_rejects_non_finite_values(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate=value, capacity=1)
            with self.subTest(value=value), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_bool_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)

    def test_rejects_initial_tokens_outside_range(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2, initial_tokens=-1)

    def test_rejects_non_positive_window_and_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=0)

    def test_rejects_non_positive_cost(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1).allow(0.0, cost=-1)

    def test_rejects_negative_or_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=1).allow(-1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=1).allow(math.nan)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1).allow(math.inf)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_on_limiter_raises(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)

    def test_decreasing_timestamp_on_sliding_window_raises(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1)
        counter.allow(5.0)
        with self.assertRaises(ValueError):
            counter.allow(4.0)

    def test_non_monotonic_trace_is_rejected_before_replay(self) -> None:
        bucket = TokenBucket(rate=1, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.allow(0.0).remaining, 4.0)

    def test_cost_length_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1, capacity=5), [0.0, 1.0], costs=[1])


if __name__ == "__main__":
    unittest.main()
