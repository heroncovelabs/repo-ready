import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


def bursts(*sizes_and_times):
    """Build a trace from (count, start_time) pairs; all requests in a burst
    share the same timestamp."""
    trace = []
    for count, start in sizes_and_times:
        trace.extend([start] * count)
    return trace


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        result = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 2)

    def test_remaining_tokens_decrease_per_admission(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        result = simulate(bucket, [0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0])

    def test_burst_then_refill_after_gap_admits_again(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        result = simulate(bucket, bursts((2, 0.0), (2, 1.0)))
        # 2 tokens at t=0, then 2 s of refill at 2/s refills the full bucket.
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True])

    def test_rejection_rate_aggregates(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        result = simulate(bucket, [0.0, 0.0, 0.5, 1.0])
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0, 0.0, 100.0, 100.0, 100.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, True, False],
        )

    def test_initial_tokens_limit_first_admissions(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4, initial_tokens=1.0)
        result = simulate(bucket, [0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False])


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, initial_tokens=0.0)
        trace = [round(0.1 * k, 1) for k in range(1, 11)]
        result = simulate(bucket, trace)
        self.assertFalse(result.decisions[8].allowed)
        self.assertTrue(result.decisions[9].allowed)

    def test_admitted_exactly_at_retry_rate_0_3(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        first = bucket.offer(0.0)
        self.assertTrue(first.allowed)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.offer(0.0 + denied.retry_after_s).allowed)

    def test_admitted_exactly_at_retry_rate_1_1(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1)
        bucket.offer(0.0)
        denied = bucket.offer(0.2)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.offer(0.2 + denied.retry_after_s).allowed)

    def test_admitted_at_retry_with_large_timestamp(self) -> None:
        base = 1_000_000_007.3
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.offer(base)
        denied = bucket.offer(base + 0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.offer(base + 0.1 + denied.retry_after_s).allowed)

    def test_partial_refill_is_not_rounded_up(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, initial_tokens=0.0)
        bucket.offer(0.0)  # denied, tokens remain 0
        denied = bucket.offer(0.9)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1, places=12)

    def test_denied_request_never_reports_zero_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.offer(1e9)
        denied = bucket.offer(1e9)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        bucket.offer(0.0)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)

    def test_admitted_requests_report_zero_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(bucket, [0.0, 0.0])
        self.assertTrue(all(d.retry_after_s == 0.0 for d in result.decisions))

    def test_denied_retry_is_admitted_on_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=0.7, capacity=2)
        bucket.offer(0.0)
        bucket.offer(0.0)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.offer(denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_admits_up_to_limit_in_one_window(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(limiter, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])

    def test_previous_window_weight_decays_linearly(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        simulate(limiter, [0.0, 0.0, 0.0, 0.0])  # 4 admitted in window 0
        # At t=1.5 half of window 0 still overlaps: estimate = 4*0.5 = 2.
        decision = limiter.offer(1.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_estimate_weights_previous_and_current(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        simulate(limiter, [0.0] * 4)  # previous count 4 in window 0
        result = simulate(limiter, [1.25] * 2)  # estimate 4*0.75 + 0 = 3
        self.assertEqual(result.decisions[0].remaining, 10 - 3 - 1)
        self.assertEqual(result.decisions[1].remaining, 10 - 3 - 2)

    def test_retry_after_is_admitted_on_retry(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        denied = limiter.offer(0.25)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.offer(0.25 + denied.retry_after_s).allowed)

    def test_retry_after_exact_value_with_previous_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        denied = limiter.offer(1.0)  # estimate 2*(1-0)+0 = 2 -> denied
        self.assertFalse(denied.allowed)
        # Estimate falls to 1.0 at t=1.5 which leaves room for one request.
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)

    def test_retry_after_at_large_timestamp_and_rate_window(self) -> None:
        base = 2_000_000_000.1
        limiter = SlidingWindowCounter(limit=1, window_s=0.3)
        limiter.offer(base)
        denied = limiter.offer(base + 0.05)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.offer(base + 0.05 + denied.retry_after_s).allowed)

    def test_window_rollover_after_two_windows_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        result = simulate(limiter, [2.5, 2.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True])

    def test_rejection_stats(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=10.0)
        result = simulate(limiter, [0.0, 1.0, 2.0, 21.0])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, factory) -> None:
        with self.assertRaises(ValueError):
            factory()

    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            self.assert_invalid(lambda rate=rate: TokenBucket(rate_per_s=rate, capacity=1))

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            self.assert_invalid(lambda capacity=capacity: TokenBucket(rate_per_s=1.0, capacity=capacity))

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        self.assert_invalid(lambda: TokenBucket(rate_per_s=1.0, capacity=0.5))

    def test_token_bucket_rejects_non_finite_parameters(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            self.assert_invalid(lambda value=value: TokenBucket(rate_per_s=value, capacity=1))
            self.assert_invalid(lambda value=value: TokenBucket(rate_per_s=1.0, capacity=value))

    def test_token_bucket_rejects_bool_and_text(self) -> None:
        self.assert_invalid(lambda: TokenBucket(rate_per_s=True, capacity=1))
        self.assert_invalid(lambda: TokenBucket(rate_per_s="1.0", capacity=1))

    def test_token_bucket_rejects_bad_initial_tokens(self) -> None:
        self.assert_invalid(lambda: TokenBucket(1.0, 2, initial_tokens=-1.0))
        self.assert_invalid(lambda: TokenBucket(1.0, 2, initial_tokens=3.0))

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            self.assert_invalid(lambda limit=limit: SlidingWindowCounter(limit=limit, window_s=1.0))

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        self.assert_invalid(lambda: SlidingWindowCounter(limit=2.5, window_s=1.0))
        self.assert_invalid(lambda: SlidingWindowCounter(limit=True, window_s=1.0))

    def test_sliding_window_rejects_non_positive_or_non_finite_window(self) -> None:
        for window in (0.0, -1.0, math.nan, math.inf):
            self.assert_invalid(lambda window=window: SlidingWindowCounter(limit=1, window_s=window))

    def test_offer_rejects_non_finite_timestamp(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            for ts in (math.nan, math.inf):
                self.assert_invalid(lambda ts=ts, limiter=limiter: limiter.offer(ts))

    def test_offer_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            limiter.offer(5.0)
            self.assert_invalid(lambda limiter=limiter: limiter.offer(4.9))

    def test_simulate_rejects_non_monotonic_trace(self) -> None:
        self.assert_invalid(lambda: simulate(TokenBucket(1.0, 5), [0.0, 2.0, 1.0]))
        self.assert_invalid(lambda: simulate(SlidingWindowCounter(5, 1.0), [0.0, 2.0, 1.0]))

    def test_simulate_rejects_non_finite_trace_before_processing(self) -> None:
        bucket = TokenBucket(1.0, 5)
        self.assert_invalid(lambda: simulate(bucket, [0.0, math.nan]))
        # Nothing was processed because the whole trace is validated first.
        self.assertEqual(bucket.offer(0.0).remaining, 4.0)

    def test_simulate_rejects_trace_before_last_seen_time(self) -> None:
        bucket = TokenBucket(1.0, 5)
        bucket.offer(10.0)
        self.assert_invalid(lambda: simulate(bucket, [9.0]))

    def test_equal_timestamps_are_monotonic(self) -> None:
        result = simulate(TokenBucket(1.0, 2), [1.0, 1.0, 1.0])
        self.assertEqual(result.stats.total, 3)


if __name__ == "__main__":
    unittest.main()
