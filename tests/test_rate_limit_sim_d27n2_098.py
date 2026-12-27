import dataclasses
import unittest

from repo_ready.rate_limit_sim_d27n2_098 import (
    Decision,
    RejectionStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_full_capacity_burst_at_once(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(5)]
        self.assertTrue(all(d.allowed for d in decisions))
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_bucket_denies_request_beyond_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)

    def test_bucket_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        bucket.try_acquire(0.0)
        # Long idle period must not accumulate more than capacity.
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_sliding_window_absorbs_up_to_limit_in_one_window(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        allowed = [window.try_acquire(0.5).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, True, False])

    def test_sliding_window_counts_previous_window_proportionally(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(window.try_acquire(0.0).allowed)
        # Halfway into the next window, 10 * 0.5 = 5 still count.
        for _ in range(5):
            self.assertTrue(window.try_acquire(1.5).allowed)
        self.assertFalse(window.try_acquire(1.5).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_one_tenth_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        t = 0.0
        for _ in range(10):
            t += 0.1
            bucket._refill(t)
        self.assertEqual(bucket._tokens, 1.0)

    def test_request_at_exact_refill_time_is_admitted_for_rate_0_3(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        retry = bucket.try_acquire(0.0).retry_after_s
        self.assertTrue(bucket.try_acquire(0.0 + retry).allowed)

    def test_request_at_exact_refill_time_is_admitted_for_rate_1_1(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1.0)
        bucket.try_acquire(5.0)
        retry = bucket.try_acquire(5.0).retry_after_s
        self.assertTrue(bucket.try_acquire(5.0 + retry).allowed)

    def test_exact_refill_is_admitted_at_large_timestamps(self) -> None:
        for start in (1e6 + 0.1, 1.7e9 + 0.3, 1e9):
            for rate in (0.3, 1.1, 0.7):
                with self.subTest(start=start, rate=rate):
                    bucket = TokenBucket(rate_per_s=rate, capacity=1.0, start_s=start)
                    bucket.try_acquire(start)
                    retry = bucket.try_acquire(start).retry_after_s
                    self.assertTrue(bucket.try_acquire(start + retry).allowed)

    def test_sliding_window_exact_retry_is_admitted_at_large_timestamps(self) -> None:
        for start in (0.0, 1e6 + 0.1, 1.7e9 + 0.3):
            with self.subTest(start=start):
                window = SlidingWindowCounter(limit=3, window_s=1.0, start_s=start)
                for _ in range(3):
                    window.try_acquire(start + 0.1)
                retry = window.try_acquire(start + 0.1).retry_after_s
                self.assertTrue(window.try_acquire(start + 0.1 + retry).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_reports_zero_wait_for_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_bucket_retry_after_matches_missing_fraction_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        # Half a token refilled after 0.125s; 0.5 token missing at 4/s.
        denied = bucket.try_acquire(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.125, places=9)

    def test_bucket_retry_after_is_zero_only_when_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        allowed = bucket.try_acquire(0.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_sliding_window_retry_waits_for_previous_window_to_decay(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(0.0)
        window.try_acquire(0.0)
        # At t=1.25 prev=2 contributes 2*0.75=1.5; need weighted<=1 -> f=0.5.
        # Earliest admit: t=1.5 (weighted = 2*0.5 = 1.0).
        denied = window.try_acquire(1.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=9)
        self.assertTrue(window.try_acquire(1.25 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_points_to_next_window_when_current_is_full(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(0.2)
        window.try_acquire(0.4)
        denied = window.try_acquire(0.6)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.try_acquire(0.6 + denied.retry_after_s).allowed)

    def test_sliding_window_denied_retry_is_positive(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=0.3)
        window.try_acquire(0.0)
        denied = window.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)


class TestRemainingTokens(unittest.TestCase):
    def test_bucket_reports_remaining_tokens_after_admission(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 2.0)
        self.assertEqual(bucket.try_acquire(0.0).remaining, 1.0)

    def test_sliding_window_reports_remaining_capacity(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        self.assertEqual(window.try_acquire(0.0).remaining, 2.0)
        denied = [window.try_acquire(0.0) for _ in range(2)]
        self.assertEqual(denied[-1].remaining, 0.0)


class TestSimulateTrace(unittest.TestCase):
    def test_trace_returns_per_request_decisions_in_order(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual([d.time_s for d in result.decisions], [0.0, 0.0, 0.0, 1.0])
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))

    def test_trace_stats_count_rejections(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate_trace(window, [0.0, 0.1, 0.2, 0.3, 0.4])
        self.assertEqual(
            result.stats,
            RejectionStats(total=5, allowed=2, rejected=3, rejection_rate=0.6),
        )

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_burst_trace_then_recovery(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        burst = [0.0] * 6
        recovery = [5.0, 6.0]
        result = simulate_trace(bucket, burst + recovery)
        allowed = [d.allowed for d in result.decisions]
        self.assertEqual(allowed, [True, True, True, False, False, False, True, True])
        self.assertEqual(result.stats.rejected, 3)

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 1.0, 0.5])
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_decisions_are_frozen(self) -> None:
        decision = TokenBucket(1.0, 1.0).try_acquire(0.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestMonotonicTime(unittest.TestCase):
    def test_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(1.0)

    def test_window_rejects_decreasing_timestamp(self) -> None:
        window = SlidingWindowCounter(2, 1.0)
        window.try_acquire(2.0)
        with self.assertRaises(ValueError):
            window.try_acquire(1.0)

    def test_trace_rejects_decreasing_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 1.0), [0.0, 2.0, 1.0])

    def test_non_finite_timestamp_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 1.0), [0.0, float("nan")])
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 1.0).try_acquire(float("inf"))

    def test_timestamp_before_start_is_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)  # type: ignore[arg-type]

    def test_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_non_integer_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.5, window_s=1.0)  # type: ignore[arg-type]

    def test_window_rejects_non_positive_window(self) -> None:
        for window_s in (0.0, -1.0, float("nan")):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)


if __name__ == "__main__":
    unittest.main()
