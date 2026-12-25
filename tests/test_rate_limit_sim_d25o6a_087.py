import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_burst_remaining_tokens_count_down(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        remaining = [bucket.try_acquire(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_burst_then_steady_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]
        report = simulate(bucket, trace)
        self.assertEqual(report.total, 7)
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.rejected, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.try_acquire(1.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, initial_tokens=0.0)
        # Each refill step of 0.1 s adds 0.1 tokens; ten of them give 1.0 token.
        for i in range(1, 10):
            self.assertFalse(bucket.try_acquire(i * 0.1).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_fractional_rate_0_3_refill_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, initial_tokens=0.0)
        # Ten seconds at 0.3 tokens/s is 3 tokens, capped at capacity 1.
        self.assertFalse(bucket.try_acquire(3.0).allowed)
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, initial_tokens=0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 2.0)

    def test_sliding_window_weighting_is_exact(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in (0.1, 0.2, 0.3, 0.4):
            self.assertTrue(counter.try_acquire(t).allowed)
        # Halfway into the next window the previous count (4) weighs 0.5 -> 2.
        # Estimate 2 + 1 <= 4 admits twice, then the third is denied.
        allowed = [counter.try_acquire(1.5).allowed for _ in range(3)]
        self.assertEqual(allowed, [True, True, False])


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, initial_tokens=0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_token_bucket_retry_is_exact_for_simple_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0.0)
        decision = bucket.try_acquire(0.0)
        self.assertAlmostEqual(decision.retry_after_s, 10.0, places=9)

    def test_token_bucket_retry_admitted_at_exactly_retry_after(self) -> None:
        for rate in (0.3, 1.1, 0.1, 7.0):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate_per_s=rate, capacity=1, initial_tokens=0.0)
                denied = bucket.try_acquire(0.0)
                self.assertFalse(denied.allowed)
                retry_at = 0.0 + denied.retry_after_s
                self.assertTrue(bucket.try_acquire(retry_at).allowed)

    def test_token_bucket_retry_admitted_at_large_timestamps(self) -> None:
        for base in (1e9 + 0.1, 1.7e12, 4.1e15):
            for rate in (0.3, 1.1):
                with self.subTest(base=base, rate=rate):
                    bucket = TokenBucket(
                        rate_per_s=rate,
                        capacity=1,
                        initial_tokens=0.0,
                        start_time_s=base,
                    )
                    denied = bucket.try_acquire(base)
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(bucket.try_acquire(base + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admitted_at_exactly_retry_after(self) -> None:
        for base in (0.0, 1e9 + 0.1, 1.7e12):
            with self.subTest(base=base):
                counter = SlidingWindowCounter(limit=3, window_s=0.7, start_time_s=base)
                t = base
                for _ in range(3):
                    t += 0.01
                    self.assertTrue(counter.try_acquire(t).allowed)
                denied = counter.try_acquire(t + 0.01)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retry_at = (t + 0.01) + denied.retry_after_s
                self.assertTrue(counter.try_acquire(retry_at).allowed)

    def test_sliding_window_retry_points_to_next_window_when_needed(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        denied = counter.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        # The window is full (2) with no previous window. In the next window the
        # previous count of 2 decays linearly: 2 * (1 - f) + 1 <= 2 at f = 0.5,
        # so the earliest admission is t = 1.5.
        self.assertAlmostEqual(0.5 + denied.retry_after_s, 1.5, places=9)
        self.assertTrue(counter.try_acquire(1.5).allowed)

    def test_sliding_window_retry_skips_to_later_window_when_prev_is_full(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.2)
        denied = counter.try_acquire(1.3)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(1.3 + denied.retry_after_s).allowed)

    def test_simulation_reports_max_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        report = simulate(bucket, [0.0, 0.0])
        self.assertEqual(report.rejected, 1)
        self.assertAlmostEqual(report.max_retry_after_s, 2.0, places=9)


class TestSimulationOutput(unittest.TestCase):
    def test_decisions_carry_timestamp_allow_retry_and_remaining(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        report = simulate(bucket, [0.0, 0.5])
        first, second = report.decisions
        self.assertEqual((first.timestamp_s, first.allowed), (0.0, True))
        self.assertEqual(first.retry_after_s, 0.0)
        self.assertEqual(first.remaining, 0.0)
        self.assertEqual((second.timestamp_s, second.allowed), (0.5, False))
        self.assertGreater(second.retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((report.total, report.allowed, report.rejected), (0, 0, 0))
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_token_bucket_rejects_out_of_range_initial_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=-0.5)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_int_limit(self) -> None:
        for limit in (2.5, True, "3"):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_and_non_numeric_values_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, True, "1.0", None):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=1).try_acquire(bad)

    def test_limiter_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_simulate_rejects_non_monotonic_trace_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Fail-closed: the bucket was not touched by the rejected trace.
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, math.nan])

    def test_start_time_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=1, start_time_s=math.inf)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1.0, start_time_s=math.nan)


if __name__ == "__main__":
    unittest.main()
