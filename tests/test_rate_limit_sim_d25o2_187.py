import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o2_187 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_bucket_starts_full_at_start_time(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0, start=100.0)
        self.assertEqual(bucket.tokens, 3.0)
        self.assertTrue(bucket.try_acquire(100.0).allowed)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.try_acquire(0.0)
        partial = bucket.try_acquire(0.25)
        self.assertFalse(partial.allowed)
        self.assertEqual(partial.remaining, 0.5)
        self.assertEqual(partial.retry_after_s, 0.25)
        admitted = bucket.try_acquire(0.5)
        self.assertTrue(admitted.allowed)
        self.assertEqual(admitted.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=4.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 3.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        first = bucket.try_acquire(0.0, cost=0.4)
        self.assertEqual(first.remaining, 0.6)
        second = bucket.try_acquire(0.0, cost=0.7)
        self.assertFalse(second.allowed)
        self.assertAlmostEqual(second.retry_after_s, 0.1)

    def test_retry_after_is_honoured(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.try_acquire(0.0, cost=2.0)
        denied = bucket.try_acquire(0.0, cost=2.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.try_acquire(denied.retry_after_s, cost=2.0).allowed)

    def test_decision_is_frozen(self) -> None:
        decision = TokenBucket(rate=1.0, capacity=1.0).try_acquire(0.0)
        self.assertIsInstance(decision, Decision)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [counter.try_acquire(t) for t in (0.0, 1.0, 2.0, 3.0)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[2].remaining, 0.0)

    def test_retry_after_when_previous_window_weighs_in(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            last = counter.try_acquire(t)
        self.assertFalse(last.allowed)
        self.assertAlmostEqual(last.retry_after_s, 10.0 + 10.0 / 3.0 - 3.0)
        self.assertEqual(last.remaining, 0.0)
        self.assertTrue(counter.try_acquire(13.5).allowed)

    def test_weighted_estimate_at_window_boundary(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertTrue(counter.try_acquire(1.0).allowed)
        self.assertFalse(counter.try_acquire(10.0).allowed)
        retry = counter.try_acquire(10.0)
        self.assertFalse(retry.allowed)
        self.assertAlmostEqual(retry.retry_after_s, 5.0)
        self.assertFalse(counter.try_acquire(12.0).allowed)
        allowed = counter.try_acquire(15.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_idle_gap_resets_previous_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.0)
        decision = counter.try_acquire(25.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_aggregates(self) -> None:
        result = simulate_token_bucket([0.0] * 7, rate=1.0, capacity=5.0)
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2.0 / 7.0)
        self.assertEqual(result.rejected_timestamps, (0.0, 0.0))
        self.assertEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(len(result.decisions), 7)

    def test_per_request_decision_fields(self) -> None:
        result = simulate_token_bucket([0.0, 0.0, 0.0], rate=1.0, capacity=2.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [1.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0.0, 0.0, 1.0])
        self.assertEqual([d.timestamp for d in result.decisions], [0.0, 0.0, 0.0])

    def test_steady_trace_is_never_rejected(self) -> None:
        result = simulate_token_bucket([0.0, 1.0, 2.0, 3.0], rate=1.0, capacity=1.0)
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)
        self.assertEqual(result.rejected_timestamps, ())

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_explicit_start_before_first_request(self) -> None:
        result = simulate_token_bucket([5.0], rate=1.0, capacity=1.0, start=0.0)
        self.assertTrue(result.decisions[0].allowed)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_bursty_trace_aggregates(self) -> None:
        result = simulate_sliding_window([0.0, 1.0, 2.0, 3.0], limit=3, window_s=10.0)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.rejected_timestamps, (3.0,))
        self.assertAlmostEqual(result.rejection_rate, 0.25)
        self.assertAlmostEqual(result.max_retry_after_s, 10.0 + 10.0 / 3.0 - 3.0)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        bad_numbers = (0, -1.0, math.nan, math.inf, True, "1", None)
        for bad in bad_numbers:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=bad)

    def test_token_bucket_rejects_non_finite_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start=math.nan)

    def test_cost_must_be_positive_and_fit_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for bad in (0.0, -1.0, 2.5, math.inf):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=bad)

    def test_timestamps_must_be_finite_and_monotonic(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(math.nan)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_simulate_token_bucket_rejects_bad_traces(self) -> None:
        bad_traces = ([1.0, 0.5], [0.0, math.inf], ["0.0"], [math.nan])
        for trace in bad_traces:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate_token_bucket(trace, rate=1.0, capacity=1.0)

    def test_simulate_token_bucket_rejects_bad_parameters_on_empty_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([], rate=1.0, capacity=-1.0)

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        for bad in (0, -1, 1.5, True, "3", None):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)  # type: ignore[arg-type]
        for bad in (0.0, -2.0, math.nan, math.inf, False):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_sliding_window_rejects_non_monotonic_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(2.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([1.0, 0.0], limit=2, window_s=10.0)


if __name__ == "__main__":
    unittest.main()
