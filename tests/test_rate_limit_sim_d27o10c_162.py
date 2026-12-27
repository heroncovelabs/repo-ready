import unittest

from repo_ready.rate_limit_sim_d27o10c_162 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(decisions[5].retry_after_s, 1.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0)
        for _ in range(4):
            bucket.try_acquire(0.0)
        self.assertEqual(bucket.tokens, 0.0)
        d = bucket.try_acquire(0.25)  # 0.5 tokens refilled, not enough
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        d = bucket.try_acquire(0.5)  # 1.0 token now available
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=3.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(100.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        d = bucket.try_acquire(0.1)  # 0.4 tokens, need 0.6 more at 4/s -> 0.15 s
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.15)
        self.assertAlmostEqual(d.remaining, 0.4)
        self.assertAlmostEqual(bucket.try_acquire(0.25).retry_after_s, 0.0)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.5)
        self.assertAlmostEqual(bucket.tokens, 0.5)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0)
        d = bucket.try_acquire(0.0, cost=4.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 6.0)
        d = bucket.try_acquire(0.0, cost=7.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1),
                               (float("inf"), 1), (True, 1), ("2", 1), (1, None)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_cost_and_time(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))

    def test_decreasing_time_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_exact_available_tokens_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0, cost=1.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_request_right_after_refused_one(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        refused = bucket.try_acquire(0.1)
        self.assertFalse(refused.allowed)
        self.assertAlmostEqual(refused.retry_after_s, 0.4)
        follow = bucket.try_acquire(0.1 + refused.retry_after_s)
        self.assertTrue(follow.allowed)
        self.assertAlmostEqual(follow.remaining, 0.0)

    def test_simulate_trace_tokens_after_rejections(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        stats = simulate_trace(bucket, [0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in stats.decisions],
                         [True, False, False, True])
        self.assertAlmostEqual(stats.decisions[2].remaining, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        results = [window.try_acquire(t) for t in (0.0, 1.0, 2.0, 3.0)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(results[3].remaining, 0.0)

    def test_retry_after_is_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(4.0)
        d = window.try_acquire(7.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 3.0)

    def test_window_slides_and_boundary_is_expired(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(5.0)
        self.assertTrue(window.try_acquire(10.0).allowed)  # 0.0 expired exactly
        self.assertFalse(window.try_acquire(10.5).allowed)
        d = window.try_acquire(15.0)  # 5.0 expired exactly
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0.0)

    def test_first_request_allowed_and_remaining_at_limit_one(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        d = window.try_acquire(0.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0.0)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_denial_immediately_after_admission_at_same_time(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        window.try_acquire(2.0)
        d = window.try_acquire(2.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 5.0)

    def test_denied_requests_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        window.try_acquire(0.0)
        self.assertFalse(window.try_acquire(1.0).allowed)
        self.assertFalse(window.try_acquire(2.0).allowed)
        self.assertTrue(window.try_acquire(10.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0),
                                (1, 0.0), (1, -1.0), (1, float("inf"))]:
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_decreasing_time_rejected(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(3.0)
        with self.assertRaises(ValueError):
            window.try_acquire(2.0)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_token_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        stats = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        self.assertEqual(stats.total, 6)
        self.assertEqual(stats.allowed, 4)
        self.assertEqual(stats.rejected, 2)
        self.assertAlmostEqual(stats.rejection_rate, 2 / 6)
        self.assertAlmostEqual(stats.max_retry_after_s, 1.0)
        self.assertEqual(
            [d.allowed for d in stats.decisions],
            [True, True, True, False, True, False],
        )
        self.assertIsInstance(stats.decisions[0], Decision)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=2.0)
        stats = simulate_trace(window, [0.0, 0.5, 1.0, 2.0, 2.4])
        self.assertEqual([d.allowed for d in stats.decisions],
                         [True, True, False, True, False])
        self.assertEqual(stats.allowed, 3)
        self.assertEqual(stats.rejected, 2)
        self.assertAlmostEqual(stats.decisions[2].retry_after_s, 1.0)
        self.assertAlmostEqual(stats.decisions[4].retry_after_s, 0.1)

    def test_empty_trace(self) -> None:
        stats = simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual((stats.total, stats.allowed, stats.rejected), (0, 0, 0))
        self.assertEqual(stats.rejection_rate, 0.0)
        self.assertEqual(stats.max_retry_after_s, 0.0)
        self.assertEqual(stats.decisions, ())

    def test_empty_trace_sliding_window(self) -> None:
        stats = simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((stats.total, stats.allowed, stats.rejected), (0, 0, 0))
        self.assertEqual(stats.rejection_rate, 0.0)

    def test_equal_timestamps_allowed_in_trace(self) -> None:
        stats = simulate_trace(TokenBucket(rate=1.0, capacity=2.0), [1.0, 1.0])
        self.assertEqual(stats.allowed, 2)
        self.assertEqual(stats.rejected, 0)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5.0), [0.0, 2.0, 1.0])

    def test_invalid_trace_values_rejected(self) -> None:
        for trace in ([0.0, float("nan")], [float("inf")], [0.0, "1.0"], [None]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate_trace(TokenBucket(rate=1.0, capacity=5.0), trace)

    def test_unsupported_limiter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(object(), [0.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
