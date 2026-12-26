import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_200 import (
    Decision,
    RejectionStats,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_full_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, start=0.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_burst_is_bounded_by_capacity_not_rate(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=3, start=0.0)
        self.assertEqual(sum(bucket.request(10.0).allowed for _ in range(10)), 3)

    def test_sliding_window_absorbs_limit_burst_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.request(1.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_sliding_window_counts_previous_window_share(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            counter.request(0.5)
        # Halfway into the next window, 4 * 0.5 = 2 of the previous count still overlap.
        self.assertEqual(counter.request(1.5).allowed, True)
        self.assertEqual(counter.request(1.5).allowed, True)
        self.assertEqual(counter.request(1.5).allowed, False)

    def test_simulate_reports_burst_rejections(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2, start=0.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.stats, RejectionStats(total=4, allowed=2, denied=2, rejection_rate=0.5))


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10, start=0.0)
        for _ in range(10):
            bucket.request(0.0)
        for ts in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            self.assertFalse(bucket.request(ts).allowed)
        decision = bucket.request(1.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining_tokens, 0.0)

    def test_partial_refill_is_reported_exactly(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10, start=0.0)
        for _ in range(10):
            bucket.request(0.0)
        self.assertEqual(bucket.request(0.9).remaining_tokens, 0.9)

    def test_refill_at_rate_0_3_is_exact(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=3, start=0.0)
        for _ in range(3):
            bucket.request(0.0)
        # 0.3 tokens/s over 10 s is exactly 3 tokens.
        decisions = [bucket.request(10.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True])
        self.assertEqual(decisions[-1].remaining_tokens, 0.0)

    def test_refill_at_rate_0_3_just_short_is_denied(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, start=0.0)
        bucket.request(0.0)
        denied = bucket.request(3.3)  # 0.99 tokens
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining_tokens, 0.99, places=12)
        self.assertTrue(bucket.request(3.3 + denied.retry_after_s).allowed)

    def test_refill_at_rate_1_1_is_exact(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=11, start=0.0)
        for _ in range(11):
            bucket.request(0.0)
        decision = bucket.request(10.0)  # exactly 11 tokens refilled
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining_tokens, 10.0)

    def test_refill_does_not_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2, start=0.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining_tokens, 1.0)

    def test_large_timestamps_keep_refill_precision(self) -> None:
        base = 1.7e9
        bucket = TokenBucket(rate=0.3, capacity=3, start=base)
        for _ in range(3):
            bucket.request(base)
        decisions = [bucket.request(base + 10.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True])

    def test_sliding_window_exact_boundary_at_large_timestamps(self) -> None:
        base = 1.7e9
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(counter.request(base).allowed)
        denied = counter.request(base + 0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.request(base + 0.5 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def assert_retry_admits(self, limiter, ts: float) -> Decision:
        denied = limiter.request(ts)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        return denied

    def test_denied_bucket_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=1000.0, capacity=1, start=0.0)
        bucket.request(0.0)
        denied = self.assert_retry_admits(bucket, 0.0)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_bucket_retry_is_admitted_at_exact_time(self) -> None:
        for rate in (0.3, 1.1, 2.0, 7.0):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate=rate, capacity=1, start=0.0)
                bucket.request(0.0)
                denied = self.assert_retry_admits(bucket, 0.0)
                self.assertTrue(bucket.request(0.0 + denied.retry_after_s).allowed)

    def test_bucket_retry_is_admitted_at_large_timestamp(self) -> None:
        for rate in (0.3, 1.1):
            with self.subTest(rate=rate):
                start = 1.7e9 + 0.1
                bucket = TokenBucket(rate=rate, capacity=1, start=start)
                bucket.request(start)
                denied = self.assert_retry_admits(bucket, start + 0.25)
                self.assertTrue(bucket.request(start + 0.25 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_is_admitted(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            counter.request(t)
        denied = self.assert_retry_admits(counter, 0.3)
        self.assertTrue(counter.request(0.3 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_moves_into_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.request(0.0)
        counter.request(0.0)
        denied = self.assert_retry_admits(counter, 0.5)
        # Previous count 2 decays linearly: admitted once 2 * (2 - t) <= 1, i.e. t >= 1.5.
        self.assertAlmostEqual(0.5 + denied.retry_after_s, 1.5, places=9)
        self.assertTrue(counter.request(0.5 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, start=0.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)


class TestTraceSimulation(unittest.TestCase):
    def test_result_contains_per_request_decisions(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, start=0.0)
        result = simulate(bucket, [0.0, 0.5, 1.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.decisions[1].timestamp, 0.5)
        self.assertGreater(result.decisions[1].retry_after_s, 0.0)
        self.assertEqual(result.decisions[1].remaining_tokens, 0.5)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats, RejectionStats(0, 0, 0, 0.0))

    def test_sliding_window_trace_stats(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(counter, [0.0, 0.1, 0.2, 0.3])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_bucket_rejects_boolean_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.5, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_negative_start_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start=-1.0)

    def test_non_finite_request_timestamp_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            bucket.request(math.inf)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.request(math.nan)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_request_timestamp_is_rejected_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_decreasing_request_timestamp_is_rejected_window(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(5.0)
        with self.assertRaises(ValueError):
            counter.request(4.0)

    def test_decreasing_trace_is_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.request(0.0).allowed, True)

    def test_trace_with_non_finite_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
