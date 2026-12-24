import math
import unittest

from repo_ready.rate_limit_sim_d24a6_106 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

TOL = 1e-9


class BurstAbsorptionTests(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_token_bucket_idle_period_does_not_exceed_capacity(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            self.assertTrue(bucket.try_acquire(0.0).allowed)
        # A long idle gap refills only up to capacity, not beyond it.
        allowed = [bucket.try_acquire(1000.0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_sliding_window_absorbs_burst_up_to_limit(self):
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        decisions = [counter.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_simulated_burst_then_steady_trace(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]
        result = simulate(bucket, trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, True, False, True, True],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 6)
        self.assertEqual(result.stats.denied, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 1 / 7, places=12)


class RefillPrecisionTests(unittest.TestCase):
    def test_token_bucket_fractional_refill_is_exact(self):
        bucket = TokenBucket(rate_per_s=3.0, capacity=10, initial_tokens=0.0)
        denied = bucket.try_acquire(0.5)  # 1.5 tokens refilled, cost 1 -> allowed
        self.assertTrue(denied.allowed)
        self.assertAlmostEqual(denied.remaining_tokens, 0.5, delta=TOL)
        self.assertAlmostEqual(bucket.tokens, 0.5, delta=TOL)

    def test_token_bucket_partial_refill_is_denied_without_loss(self):
        bucket = TokenBucket(rate_per_s=4.0, capacity=10, initial_tokens=0.0)
        decision = bucket.try_acquire(0.1)  # only 0.4 tokens available
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining_tokens, 0.4, delta=TOL)
        # The partial refill is kept: 0.6 more seconds yields 2.4 more tokens.
        self.assertAlmostEqual(bucket.try_acquire(0.7).remaining_tokens, 1.8, delta=TOL)

    def test_token_bucket_refill_is_path_independent(self):
        # Refilling in 100 small steps must equal one refill over the whole span.
        many_steps = TokenBucket(rate_per_s=0.3, capacity=50, initial_tokens=0.0)
        for i in range(1, 101):
            many_steps.try_acquire(i * 0.1, cost=1e-9)
        expected = 0.3 * 10.0 - 100 * 1e-9
        self.assertAlmostEqual(many_steps.tokens, expected, delta=1e-12)

    def test_sliding_window_weighted_estimate(self):
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        self.assertTrue(counter.try_acquire(0.0, cost=10).allowed)
        # Next window starts with the full previous count weighted 1.0.
        self.assertFalse(counter.try_acquire(1.0).allowed)
        # Halfway through, the previous window weighs 0.5 -> estimate 5.0.
        half = counter.try_acquire(1.5, cost=5)
        self.assertTrue(half.allowed)
        self.assertAlmostEqual(half.remaining_tokens, 0.0, delta=TOL)
        self.assertFalse(counter.try_acquire(1.5).allowed)

    def test_sliding_window_remaining_tracks_decay(self):
        counter = SlidingWindowCounter(limit=8, window_s=2.0)
        counter.try_acquire(0.0, cost=8)
        # Window rolls at t=2.0; at t=3.0 previous weight is 0.5 -> estimate 4.
        decision = counter.try_acquire(3.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining_tokens, 3.0, delta=TOL)


class RetryAfterTests(unittest.TestCase):
    def test_token_bucket_retry_after_for_single_token(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        for _ in range(4):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, delta=TOL)
        self.assertFalse(bucket.try_acquire(0.4).allowed)
        self.assertTrue(bucket.try_acquire(0.5 + 1e-6).allowed)

    def test_token_bucket_retry_after_scales_with_cost(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.try_acquire(0.0, cost=4)
        decision = bucket.try_acquire(0.0, cost=3)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5, delta=TOL)

    def test_token_bucket_retry_after_accounts_for_partial_refill(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.try_acquire(0.0, cost=4)
        decision = bucket.try_acquire(0.25)  # 0.5 refilled, need 0.5 more
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25, delta=TOL)

    def test_allowed_decision_has_zero_retry_after(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_after_waits_for_window_roll(self):
        counter = SlidingWindowCounter(limit=4, window_s=2.0)
        counter.try_acquire(0.0, cost=4)
        # Denied with no previous-window weight: must wait for the window to roll.
        denied = counter.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0, delta=TOL)
        self.assertFalse(counter.try_acquire(2.4).allowed)
        self.assertTrue(counter.try_acquire(2.5).allowed)

    def test_sliding_window_retry_after_from_previous_window_decay(self):
        counter = SlidingWindowCounter(limit=4, window_s=2.0)
        counter.try_acquire(0.0, cost=2)
        counter.try_acquire(2.0, cost=2)  # prev=2, curr=2 in window 1
        denied = counter.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        # est(t) = 2*(1 - (t-2)/2) + 2 + 1 <= 4  ->  t >= 3.0 (retry 1.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.0, delta=TOL)
        self.assertFalse(counter.try_acquire(2.99).allowed)
        self.assertTrue(counter.try_acquire(3.0 + 1e-6).allowed)

    def test_simulated_denials_carry_retry_after(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        result = simulate(bucket, [0.0, 0.0, 0.25, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, False, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0, delta=TOL)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 0.75, delta=TOL)


class ValidationTests(unittest.TestCase):
    def assertInvalid(self, factory):
        with self.assertRaises(ValueError):
            factory()

    def test_token_bucket_rejects_non_positive_rate(self):
        for rate in (0, -1.0):
            self.assertInvalid(lambda rate=rate: TokenBucket(rate, 5))

    def test_token_bucket_rejects_non_positive_capacity(self):
        for capacity in (0, -3.0):
            self.assertInvalid(lambda capacity=capacity: TokenBucket(1.0, capacity))

    def test_token_bucket_rejects_non_finite_parameters(self):
        for value in (math.nan, math.inf, -math.inf):
            self.assertInvalid(lambda value=value: TokenBucket(value, 5))
            self.assertInvalid(lambda value=value: TokenBucket(1.0, value))
            self.assertInvalid(lambda value=value: TokenBucket(1.0, 5, start_time=value))

    def test_token_bucket_rejects_bad_initial_tokens(self):
        self.assertInvalid(lambda: TokenBucket(1.0, 5, initial_tokens=-0.1))
        self.assertInvalid(lambda: TokenBucket(1.0, 5, initial_tokens=5.1))

    def test_token_bucket_rejects_bool_and_string_numbers(self):
        self.assertInvalid(lambda: TokenBucket(True, 5))
        self.assertInvalid(lambda: TokenBucket(1.0, "5"))

    def test_sliding_window_rejects_invalid_limit(self):
        for limit in (0, -2, 2.5, True):
            self.assertInvalid(lambda limit=limit: SlidingWindowCounter(limit, 1.0))

    def test_sliding_window_rejects_invalid_window(self):
        for window in (0, -1.0, math.nan, math.inf):
            self.assertInvalid(lambda window=window: SlidingWindowCounter(3, window))

    def test_non_monotonic_request_time_rejected(self):
        bucket = TokenBucket(1.0, 5)
        bucket.try_acquire(2.0)
        self.assertInvalid(lambda: bucket.try_acquire(1.0))
        counter = SlidingWindowCounter(3, 1.0)
        counter.try_acquire(2.0)
        self.assertInvalid(lambda: counter.try_acquire(1.999))

    def test_non_finite_request_time_rejected(self):
        bucket = TokenBucket(1.0, 5)
        self.assertInvalid(lambda: bucket.try_acquire(math.nan))
        self.assertInvalid(lambda: bucket.try_acquire(math.inf))

    def test_invalid_cost_rejected(self):
        bucket = TokenBucket(1.0, 5)
        for cost in (0.0, -1.0, math.nan, math.inf):
            self.assertInvalid(lambda cost=cost: bucket.try_acquire(0.0, cost=cost))
        self.assertInvalid(lambda: bucket.try_acquire(0.0, cost=5.5))
        counter = SlidingWindowCounter(3, 1.0)
        self.assertInvalid(lambda: counter.try_acquire(0.0, cost=4))

    def test_non_monotonic_trace_rejected_before_mutation(self):
        bucket = TokenBucket(1.0, 2)
        self.assertInvalid(lambda: simulate(bucket, [0.0, 1.0, 0.5]))
        self.assertEqual(bucket.tokens, 2.0)
        self.assertEqual(bucket.last_time, 0.0)

    def test_non_finite_trace_rejected(self):
        bucket = TokenBucket(1.0, 2)
        self.assertInvalid(lambda: simulate(bucket, [0.0, math.nan]))
        self.assertInvalid(lambda: simulate(bucket, [0.0, (1.0, math.inf)]))
        self.assertEqual(bucket.tokens, 2.0)

    def test_malformed_trace_item_rejected(self):
        bucket = TokenBucket(1.0, 2)
        self.assertInvalid(lambda: simulate(bucket, [(0.0, 1.0, 2.0)]))
        self.assertInvalid(lambda: simulate(bucket, [(0.0, 0.0)]))
        self.assertInvalid(lambda: simulate(bucket, [(0.0, 3.0)]))

    def test_trace_before_limiter_time_rejected(self):
        bucket = TokenBucket(1.0, 2)
        bucket.try_acquire(5.0)
        self.assertInvalid(lambda: simulate(bucket, [4.0]))

    def test_equal_timestamps_are_monotonic(self):
        bucket = TokenBucket(1.0, 2)
        result = simulate(bucket, [1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])


class SimulationStatsTests(unittest.TestCase):
    def test_empty_trace_has_zero_rejection_rate(self):
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_weighted_costs_in_trace(self):
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        result = simulate(counter, [(0.0, 4.0), (0.1, 4.0), (0.2, 4.0)])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 1 / 3, places=12)

    def test_decisions_record_time_and_cost(self):
        result = simulate(TokenBucket(1.0, 5), [(0.5, 2.0)])
        decision = result.decisions[0]
        self.assertEqual(decision.time_s, 0.5)
        self.assertEqual(decision.cost, 2.0)
        self.assertTrue(decision.allowed)

    def test_simulation_is_deterministic(self):
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 0.9, 1.7]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
