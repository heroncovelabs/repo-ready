import dataclasses
import math
import unittest

from repo_ready.rate_limit_sim_d27o9b_087 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    TraceReport,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_starts_full_and_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_remaining_reports_tokens_left(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        self.assertEqual([bucket.acquire(0.0).remaining for _ in range(3)], [2.0, 1.0, 0.0])

    def test_bucket_never_exceeds_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        bucket.acquire(0.0)
        decisions = [bucket.acquire(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        decisions = [window.acquire(0.25) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_sliding_window_previous_window_weighted_by_overlap(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            window.acquire(0.0)
        # At t=1.5 the previous window (4 admitted) overlaps by half: estimate 2.
        decisions = [window.acquire(1.5) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])

    def test_sliding_window_previous_window_fully_expired(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.acquire(0.0)
        window.acquire(0.0)
        self.assertTrue(window.acquire(2.0).allowed)
        self.assertTrue(window.acquire(2.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_one_tenth_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        for _ in range(10):
            bucket.acquire(0.0)
        decisions = [bucket.acquire(round(step * 0.1, 10)) for step in range(1, 11)]
        self.assertFalse(decisions[-2].allowed)
        self.assertTrue(decisions[-1].allowed)
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_fractional_rate_refill_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(10.0 / 3.0)  # 0.3 * 10/3 == 1.0 exactly in decimal
        self.assertTrue(decision.allowed)

    def test_retry_after_is_never_zero_when_denied(self) -> None:
        for rate in (0.3, 1.1, 0.7):
            bucket = TokenBucket(rate_per_s=rate, capacity=1.0)
            bucket.acquire(0.0)
            self.assertGreater(bucket.acquire(0.0).retry_after_s, 0.0)


class TestRetryAfter(unittest.TestCase):
    def assert_admitted_at_retry(self, limiter, now: float) -> None:
        decision = limiter.acquire(now)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)
        self.assertTrue(limiter.acquire(now + decision.retry_after_s).allowed)

    def test_bucket_retry_admits_at_exact_retry_time(self) -> None:
        for rate in (0.3, 1.1, 2.0):
            for start in (0.0, 1234567.891, 1.7e9 + 0.1):
                bucket = TokenBucket(rate_per_s=rate, capacity=2.0, start_s=start)
                bucket.acquire(start)
                bucket.acquire(start)
                self.assert_admitted_at_retry(bucket, start)

    def test_bucket_retry_value_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.0)
        self.assertEqual(decision.retry_after_s, 2.0)

    def test_bucket_retry_accounts_for_partial_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.25)
        self.assertEqual(decision.retry_after_s, 0.75)

    def test_window_retry_admits_at_exact_retry_time(self) -> None:
        for window_s in (1.0, 0.3, 60.0):
            for start in (0.0, 1e9 + 0.1):
                window = SlidingWindowCounter(limit=3, window_s=window_s, start_s=start)
                for _ in range(3):
                    window.acquire(start)
                self.assert_admitted_at_retry(window, start)

    def test_window_retry_after_roll_over(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            window.acquire(0.0)
        decision = window.acquire(0.0)
        self.assertEqual(decision.retry_after_s, 1.25)
        self.assertTrue(window.acquire(1.25).allowed)

    def test_retry_is_large_timestamp_safe(self) -> None:
        for start in (1e9 + 0.1, 1.7e9 + 0.3, 123456789.123):
            bucket = TokenBucket(rate_per_s=1.1, capacity=1.0, start_s=start)
            bucket.acquire(start)
            self.assert_admitted_at_retry(bucket, start)


class TestTraceSimulation(unittest.TestCase):
    def test_trace_returns_per_request_decisions(self) -> None:
        report = simulate_trace(
            SlidingWindowCounter(limit=4, window_s=1.0), [0, 0, 0, 0, 0, 1.0, 1.5]
        )
        self.assertIsInstance(report, TraceReport)
        self.assertTrue(all(isinstance(d, Decision) for d in report.decisions))
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, True, True, False, False, True],
        )
        self.assertEqual(report.decisions[4].retry_after_s, 1.25)

    def test_trace_aggregate_stats(self) -> None:
        report = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=2.0), [0.0] * 5)
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 2)
        self.assertEqual(report.denied, 3)
        self.assertAlmostEqual(report.rejection_rate, 0.6)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual((report.total, report.denied, report.rejection_rate), (0, 0, 0.0))

    def test_decisions_are_frozen(self) -> None:
        decision = Decision(0.0, True, 0.0, 1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_rejects_non_finite_parameters(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=bad)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=bad)

    def test_rejects_bool_and_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1.0)  # type: ignore[arg-type]

    def test_window_rejects_bad_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window_s in (0.0, -1.0):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.acquire(math.nan)
        with self.assertRaises(ValueError):
            bucket.acquire(math.inf)
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.nan])

    def test_non_monotonic_single_request_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.acquire(5.0)
        with self.assertRaises(ValueError):
            window.acquire(4.0)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        limiter = TokenBucket(rate_per_s=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate_trace(limiter, [0.0, 2.0, 1.0])
        self.assertTrue(limiter.acquire(0.0).allowed)

    def test_trace_before_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=10.0), [5.0])


if __name__ == "__main__":
    unittest.main()
