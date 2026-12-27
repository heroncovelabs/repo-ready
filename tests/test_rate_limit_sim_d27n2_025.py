import dataclasses
import unittest

from repo_ready.rate_limit_sim_d27n2_025 import (
    Decision,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)
        self.assertEqual(decisions[0].remaining, 4.0)

    def test_rejected_request_leaves_tokens_unchanged(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(bucket.tokens, 0.0)

    def test_weighted_cost_is_taken_from_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0)
        decision = bucket.try_acquire(0.0, cost=4.0)
        self.assertEqual(decision, Decision(0.0, 4.0, True, 6.0, 0.0))

    def test_tokens_never_exceed_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.try_acquire(0.0)
        partial = bucket.try_acquire(0.25)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.5)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        allowed = bucket.try_acquire(0.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_over_multiple_intervals_accumulates(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=10.0)
        bucket.try_acquire(0.0, cost=10.0)
        first = bucket.try_acquire(0.5)  # refill 2.0, cost 1 -> 1.0 left
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        decision = bucket.try_acquire(1.0, cost=3.0)  # 1.0 + 4*0.5 = 3.0
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_start_offset_is_honoured(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start=100.0)
        self.assertEqual(bucket.last_timestamp, 100.0)
        self.assertTrue(bucket.try_acquire(100.0).allowed)
        self.assertFalse(bucket.try_acquire(100.5).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_retry_after_shrinks_with_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.25)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)

    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_retry_after_for_large_cost(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0)
        bucket.try_acquire(0.0, cost=10.0)
        denied = bucket.try_acquire(1.0, cost=6.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class TestTokenBucketInvalidInput(unittest.TestCase):
    def test_non_positive_rate_rejected(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)

    def test_non_positive_capacity_rejected(self) -> None:
        for bad in (0, -2.5):
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=bad)

    def test_non_finite_and_non_numeric_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "2", None, True):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)

    def test_negative_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start=-1.0)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_negative_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(-0.1)

    def test_non_positive_cost_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for bad in (0.0, -1.0):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                bucket.try_acquire(0.0, cost=bad)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)

    def test_failed_call_does_not_change_state(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(1.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.5)
        self.assertEqual(bucket.last_timestamp, 1.0)
        self.assertAlmostEqual(bucket.tokens, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertTrue(counter.try_acquire(1.0).allowed)
        denied = counter.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_remaining_counts_free_slots(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 2.0)
        self.assertEqual(counter.try_acquire(1.0).remaining, 1.0)
        self.assertEqual(counter.try_acquire(2.0).remaining, 0.0)

    def test_retry_after_is_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.0)
        denied = counter.try_acquire(2.0)
        self.assertAlmostEqual(denied.retry_after_s, 8.0)

    def test_slot_reopens_after_window_boundary(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(1.0)
        self.assertFalse(counter.try_acquire(9.9).allowed)
        # Request at exactly t=0 + window is outside (t - window, t].
        self.assertTrue(counter.try_acquire(10.0).allowed)

    def test_retry_after_uses_oldest_allowed_entry_after_a_roll(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(5.0)
        denied = counter.try_acquire(6.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 4.0)
        rolled = counter.try_acquire(10.0)
        self.assertTrue(rolled.allowed)
        self.assertEqual(rolled.remaining, 0.0)

    def test_simulate_reports_largest_retry_after_in_window_trace(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        trace = [(0.0, 1.0), (5.0, 1.0), (6.0, 1.0), (7.0, 1.0)]
        result = simulate(counter, trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False])
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 4.0)
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 3.0)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 4.0)

    def test_denied_requests_do_not_occupy_slots(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(1.0).allowed)
        self.assertFalse(counter.try_acquire(4.0).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)

    def test_non_unit_cost_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(0.0, cost=2.0)

    def test_invalid_parameters_rejected(self) -> None:
        for bad in (0, -1, 2.0, True, "3"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
        for bad in (0.0, -1.0, float("nan")):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=5.0)
        counter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_bucket_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        trace = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (2.0, 1.0)]
        result = simulate(bucket, trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, True],
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.2)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_window_trace_stats(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        trace = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (10.0, 1.0)]
        result = simulate(counter, trace)
        self.assertEqual(
            result.stats,
            SimulationStats(
                total=4,
                allowed=3,
                rejected=1,
                rejection_rate=0.25,
                max_retry_after_s=8.0,
            ),
        )

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats, SimulationStats(0, 0, 0, 0.0, 0.0))

    def test_all_allowed_has_zero_rejection_rate(self) -> None:
        result = simulate(SlidingWindowCounter(limit=5, window_s=1.0), [(0.0, 1.0)])
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_equal_timestamps_are_monotonic(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=2.0), [(1.0, 1.0), (1.0, 1.0)])
        self.assertEqual(result.stats.allowed, 2)

    def test_decisions_are_deterministic(self) -> None:
        trace = [(0.0, 1.0), (0.1, 2.0), (0.2, 1.0), (3.0, 1.0)]
        first = simulate(TokenBucket(rate=1.5, capacity=3.0), trace)
        second = simulate(TokenBucket(rate=1.5, capacity=3.0), trace)
        self.assertEqual(first, second)

    def test_result_is_frozen(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.stats = SimulationStats(1, 1, 0, 0.0, 0.0)  # type: ignore[misc]

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5.0), [(2.0, 1.0), (1.0, 1.0)])

    def test_malformed_trace_items_rejected(self) -> None:
        bucket_factory = lambda: TokenBucket(rate=1.0, capacity=5.0)  # noqa: E731
        bad_traces = [
            [5.0],
            [(1.0,)],
            [(1.0, 1.0, 1.0)],
            ["ab"],
            [None],
            [(float("nan"), 1.0)],
            [(-1.0, 1.0)],
        ]
        for trace in bad_traces:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(bucket_factory(), trace)

    def test_invalid_cost_in_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5.0), [(0.0, 0.0)])

    def test_limiter_without_try_acquire_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [])


if __name__ == "__main__":
    unittest.main()
