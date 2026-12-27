import time
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d27o10c_050 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_token_bucket_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        for _ in range(3):
            bucket.try_acquire(0.0)
        # Long idle period: refill caps at capacity rather than accumulating.
        decisions = [bucket.try_acquire(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True] * 3 + [False])

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.try_acquire(1.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_sliding_window_weights_previous_window(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(0.5).allowed)
        # Halfway into the next window, 10 * 0.5 = 5 of the previous count still
        # overlaps, so five more requests fit and the sixth is denied.
        decisions = [counter.try_acquire(1.5) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_accumulated_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        t = 0.0
        for _ in range(9):
            t += 0.1
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_ten_multiplied_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        self.assertTrue(bucket.try_acquire(10 * 0.1).allowed)

    def test_refill_at_rate_0_3_admits_after_exact_interval(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.try_acquire(0.0)
        # 1 token at 0.3 tokens/s takes 1/0.3 s to accrue.
        self.assertTrue(bucket.try_acquire(1.0 / 0.3).allowed)

    def test_refill_at_rate_1_1_admits_after_exact_interval(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        bucket.try_acquire(0.0)
        self.assertTrue(bucket.try_acquire(1.0 / 1.1).allowed)

    def test_sliding_window_rate_is_decayed_linearly(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=0.3)
        for _ in range(3):
            counter.try_acquire(0.0)
        # At the start of the next window the previous count still weighs 1.0.
        self.assertFalse(counter.try_acquire(0.3).allowed)
        # Halfway through the window the previous count weighs 0.5 * 3 = 1.5,
        # so one more request fits (1.5 + 1 <= 3) and the next one does not.
        self.assertTrue(counter.try_acquire(0.45).allowed)
        self.assertFalse(counter.try_acquire(0.45).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_allowed_request_reports_zero_retry(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        decision = bucket.try_acquire(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_denied_request_never_reports_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)

    def test_token_bucket_retry_is_admitted_exactly(self) -> None:
        for rate in (0.3, 1.1, 2.7):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate=rate, capacity=1.0)
                bucket.try_acquire(0.0)
                denied = bucket.try_acquire(0.1)
                self.assertFalse(denied.allowed)
                self.assertTrue(
                    bucket.try_acquire(0.1 + denied.retry_after_s).allowed
                )

    def test_sliding_window_retry_is_admitted_exactly(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.try_acquire(0.0)
        denied = counter.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        # Previous count 10 must decay to 9 (weight 0.9) -> at t = 1.1.
        self.assertAlmostEqual(denied.retry_after_s, 0.6, places=9)
        self.assertTrue(counter.try_acquire(0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_is_positive_when_denied(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.try_acquire(0.0)
        denied = counter.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_is_admitted_at_large_timestamps(self) -> None:
        base = 1e9
        bucket = TokenBucket(rate=1.1, capacity=1.0, start=base)
        bucket.try_acquire(base)
        denied = bucket.try_acquire(base + 0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.try_acquire(base + 0.1 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_is_admitted_at_large_timestamps(self) -> None:
        base = 1e9
        counter = SlidingWindowCounter(limit=2, window_s=0.7, start=base)
        counter.try_acquire(base)
        counter.try_acquire(base)
        denied = counter.try_acquire(base + 0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.try_acquire(base + 0.1 + denied.retry_after_s).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_sliding_window_rejects_non_positive_limit_or_window(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=5, window_s=0.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=-1, window_s=1.0)

    def test_non_finite_parameters_are_rejected(self) -> None:
        bad = (float("nan"), float("inf"), float("-inf"))
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=value)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=1.0, start=value)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=value, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)

    def test_boolean_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)

    def test_non_monotonic_request_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_non_finite_request_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("inf"))

    def test_non_monotonic_trace_is_rejected_before_running(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The invalid trace must not have consumed any tokens.
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_trace_earlier_than_limiter_clock_is_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            simulate(counter, [3.5, 2.0])

    def test_non_finite_trace_entry_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, float("nan")])


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_reports_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        report = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 2.0])
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, False, True],
        )
        self.assertEqual(report.stats.total, 5)
        self.assertEqual(report.stats.allowed, 3)
        self.assertEqual(report.stats.denied, 2)
        self.assertAlmostEqual(report.stats.rejection_rate, 0.4)
        self.assertEqual(report.decisions[2].remaining, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(report.stats.total, 0)
        self.assertEqual(report.stats.rejection_rate, 0.0)

    def test_simulation_is_deterministic_and_clock_free(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.0]
        first = simulate(SlidingWindowCounter(limit=2, window_s=1.0), trace)
        with mock.patch.object(time, "time", side_effect=AssertionError), \
                mock.patch.object(time, "monotonic", side_effect=AssertionError):
            second = simulate(SlidingWindowCounter(limit=2, window_s=1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
