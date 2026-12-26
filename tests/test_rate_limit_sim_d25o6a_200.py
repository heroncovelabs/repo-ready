import unittest

from repo_ready.rate_limit_sim_d25o6a_200 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    TraceStats,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.allow(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(decisions[5].remaining, 0.0)

    def test_denied_request_returns_exact_decision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertEqual(denied, Decision(0.0, 1.0, False, 0.5, 0.0))

    def test_allowed_decision_fields(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        self.assertEqual(bucket.allow(1.5, cost=2.0), Decision(1.5, 2.0, True, 0.0, 1.0))

    def test_bucket_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.allow(0.0)
        self.assertTrue(bucket.allow(1000.0).allowed)
        self.assertEqual(bucket.tokens, 1.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_proportional_to_elapsed_time(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0)
        for _ in range(4):
            bucket.allow(0.0)
        self.assertFalse(bucket.allow(0.0).allowed)
        decision = bucket.allow(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_refill_exact_boundary_allows(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(1.0).allowed)
        self.assertTrue(bucket.allow(2.0).allowed)

    def test_fractional_refill_accumulates(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=10.0)
        bucket.allow(0.0, cost=10.0)
        for step in range(1, 5):
            bucket.allow(step * 0.125)
        self.assertAlmostEqual(bucket.tokens, 0.0, places=9)
        self.assertTrue(bucket.allow(1.0 + 0.25, cost=1.0).allowed)

    def test_first_request_starts_full_regardless_of_time(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertEqual(bucket.allow(100.0).remaining, 1.0)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_for_multi_token_cost(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        bucket.allow(0.0, cost=5.0)
        decision = bucket.allow(0.5, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)

    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_waiting_retry_after_then_succeeds(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_enforced_within_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.allow(0.0), Decision(0.0, 1.0, True, 0.0, 1.0))
        self.assertEqual(window.allow(1.0), Decision(1.0, 1.0, True, 0.0, 0.0))
        denied = window.allow(2.0)
        self.assertEqual(denied, Decision(2.0, 1.0, False, 8.0, 0.0))

    def test_old_requests_leave_window_at_exact_boundary(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.allow(0.0)
        window.allow(1.0)
        self.assertFalse(window.allow(9.9).allowed)
        self.assertTrue(window.allow(10.0).allowed)
        self.assertFalse(window.allow(10.5).allowed)
        self.assertTrue(window.allow(11.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        window.allow(0.0)
        for t in (1.0, 2.0, 3.0):
            self.assertFalse(window.allow(t).allowed)
        self.assertEqual(window.allow(5.0).remaining, 0.0)

    def test_retry_after_points_to_oldest_request(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=4.0)
        window.allow(1.0)
        window.allow(2.0)
        window.allow(3.0)
        # Oldest accepted request is at t=1.0 and leaves the window at t=5.0.
        self.assertAlmostEqual(window.allow(3.5).retry_after_s, 1.5)

    def test_limit_one_window_behaves_like_spacing(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(window.allow(0.0).allowed)
        self.assertFalse(window.allow(0.999).allowed)
        self.assertTrue(window.allow(1.0).allowed)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_aggregates_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        trace = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (2.0, 1.0)]
        stats = simulate_trace(bucket, trace)
        self.assertIsInstance(stats, TraceStats)
        self.assertEqual(stats.total, 5)
        self.assertEqual(stats.allowed, 4)
        self.assertEqual(stats.denied, 1)
        self.assertAlmostEqual(stats.rejection_rate, 0.2)
        self.assertAlmostEqual(stats.max_retry_after_s, 1.0)
        self.assertEqual(len(stats.decisions), 5)
        self.assertFalse(stats.decisions[3].allowed)
        self.assertTrue(stats.decisions[4].allowed)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        stats = simulate_trace(window, [(0.0, 1), (1.0, 1), (2.0, 1), (10.0, 1)])
        self.assertEqual((stats.allowed, stats.denied), (3, 1))
        self.assertAlmostEqual(stats.rejection_rate, 0.25)
        self.assertAlmostEqual(stats.max_retry_after_s, 8.0)

    def test_all_allowed_trace(self) -> None:
        stats = simulate_trace(TokenBucket(rate=1.0, capacity=10.0), [(0.0, 1.0)])
        self.assertEqual((stats.allowed, stats.denied, stats.rejection_rate), (1, 0, 0.0))
        self.assertEqual(stats.max_retry_after_s, 0.0)

    def test_empty_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [])

    def test_decreasing_timestamps_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [(2.0, 1.0), (1.0, 1.0)])

    def test_malformed_entries_raise(self) -> None:
        bad_entries = [(1.0,), "ab", None, (float("nan"), 1.0), (-1.0, 1.0)]
        for entry in bad_entries:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [entry])

    def test_sliding_window_rejects_non_unit_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [(0.0, 2)])

    def test_unsupported_limiter_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(object(), [(0.0, 1.0)])  # type: ignore[arg-type]


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0, float("inf"), float("nan"), True, "2"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)  # type: ignore[arg-type]

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0, float("inf"), None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)  # type: ignore[arg-type]

    def test_token_bucket_rejects_bad_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 3.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost=cost)

    def test_token_bucket_rejects_bad_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for now in (-0.5, float("nan"), float("inf"), "0"):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.allow(now)  # type: ignore[arg-type]

    def test_token_bucket_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -3, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]

    def test_sliding_window_rejects_bad_window(self) -> None:
        for window_s in (0.0, -1.0, float("nan")):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_sliding_window_rejects_time_going_backwards(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.allow(3.0)
        with self.assertRaises(ValueError):
            window.allow(2.0)


if __name__ == "__main__":
    unittest.main()
