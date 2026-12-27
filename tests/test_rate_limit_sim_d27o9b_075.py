import unittest

from repo_ready.rate_limit_sim_d27o9b_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_capacity_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.acquire(10.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_initial_tokens_limit_first_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=2)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(0.0).allowed)

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        self.assertEqual(bucket.acquire(0.0).remaining, 2.0)
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)
        self.assertEqual(bucket.acquire(0.0).remaining, 0.0)

    def test_bucket_never_exceeds_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 1.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 0.0)
        self.assertFalse(bucket.acquire(1000.0).allowed)


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10, initial_tokens=0)
        self.assertFalse(bucket.acquire(0.0).allowed)  # starts the clock
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.acquire(t).allowed)  # 0.1 .. 0.9 tokens
        t += 0.1  # float sum drifts to 0.9999999999999999
        decision = bucket.acquire(t)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_of_point_one_per_step_is_exact_at_rate_10(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        bucket.acquire(0.0)
        self.assertTrue(bucket.acquire(0.1).allowed)
        self.assertFalse(bucket.acquire(0.1).allowed)

    def test_fractional_rate_0_3_admitted_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(0.0 + denied.retry_after_s).allowed)

    def test_fractional_rate_1_1_admitted_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=2, initial_tokens=0)
        bucket.acquire(5.0)
        denied = bucket.acquire(5.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(5.0 + denied.retry_after_s).allowed)

    def test_large_timestamp_retry_is_admitted(self) -> None:
        base = 1.7e9 + 0.123
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        self.assertTrue(bucket.acquire(base).allowed)
        denied = bucket.acquire(base)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.acquire(base + denied.retry_after_s).allowed)

    def test_accumulated_float_timestamps_still_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        t = 0.0
        bucket.acquire(t)
        for _ in range(10):
            t += 0.1
        self.assertTrue(bucket.acquire(t).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_denied_request_never_waits_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1000.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4, initial_tokens=0)
        denied = bucket.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)

    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertEqual(bucket.acquire(0.0).retry_after_s, 0.0)

    def test_partial_refill_reduces_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75, places=12)

    def test_multi_token_cost_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=5, initial_tokens=1)
        denied = bucket.acquire(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)
        self.assertTrue(bucket.acquire(denied.retry_after_s, cost=3).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_fixed_window_admits_up_to_limit_in_one_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [counter.acquire(1.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_previous_window_weight_decays_across_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(counter.acquire(9.0).allowed)
        # At t=10 the previous window still weighs 1.0 -> estimate 4.
        self.assertFalse(counter.acquire(10.0).allowed)
        # At t=15 previous weighs 0.5 -> estimate 2, so two more fit.
        self.assertTrue(counter.acquire(15.0).allowed)
        self.assertTrue(counter.acquire(15.0).allowed)
        self.assertFalse(counter.acquire(15.0).allowed)

    def test_burst_absorbed_then_recovers_after_window(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        self.assertEqual(sum(counter.acquire(0.0).allowed for _ in range(10)), 5)
        self.assertTrue(counter.acquire(2.0).allowed)

    def test_retry_after_admitted_exactly(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.acquire(9.0)
        denied = counter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(counter.acquire(0.0).allowed)
        denied = counter.acquire(0.5)
        self.assertFalse(denied.allowed)
        # Previous count 1 decays to 0 at t=2.0, so the earliest admission is 2.0.
        self.assertAlmostEqual(0.5 + denied.retry_after_s, 2.0, places=9)
        self.assertTrue(counter.acquire(0.5 + denied.retry_after_s).allowed)

    def test_retry_after_fractional_window_exact_admission(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=0.3)
        for _ in range(3):
            self.assertTrue(counter.acquire(0.6).allowed)
        denied = counter.acquire(0.6)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.acquire(0.6 + denied.retry_after_s).allowed)

    def test_remaining_reports_estimate_headroom(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        self.assertEqual(counter.acquire(1.0).remaining, 2.0)
        self.assertEqual(counter.acquire(1.0).remaining, 1.0)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 5.0, 5.0]
        result = simulate_trace(bucket, trace)
        self.assertEqual(len(result.decisions), 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, True],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)
        self.assertEqual(result.decisions[0].timestamp, 0.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_sliding_window_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        # At t=1.0 the previous window still fully overlaps (estimate 2), so
        # denial persists; at t=2.0 the previous window has expired.
        result = simulate_trace(counter, [0.0, 0.0, 0.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.stats.rejected, 1)

    def test_retry_after_driven_client_is_admitted(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        bucket.acquire(0.0)
        first = simulate_trace(bucket, [0.0])
        retry_at = 0.0 + first.decisions[0].retry_after_s
        self.assertTrue(simulate_trace(bucket, [retry_at]).decisions[0].allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2, 0.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_bad_initial_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=-1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=3)

    def test_token_bucket_rejects_bool_and_str_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1", capacity=1)

    def test_cost_must_be_positive_and_fit_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0, -1.0, float("nan")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.acquire(float("nan"))
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.acquire(float("inf"))

    def test_non_monotonic_timestamp_rejected_by_limiter(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.acquire(5.0)
        with self.assertRaises(ValueError):
            counter.acquire(4.0)

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        # Fail-closed: nothing was consumed from the bucket.
        self.assertEqual(bucket.acquire(2.0).remaining, 4.0)

    def test_trace_with_non_finite_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, float("nan")])


if __name__ == "__main__":
    unittest.main()
