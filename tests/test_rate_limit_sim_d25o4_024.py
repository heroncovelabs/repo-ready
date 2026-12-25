import unittest

from repo_ready.rate_limit_sim_d25o4_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_over_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        timestamps = [round(0.01 * i, 2) for i in range(1, 10)]
        for ts in timestamps:
            decision = bucket.request(ts)
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, ts * 10.0)
        self.assertTrue(bucket.request(0.1).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0)
        bucket.request(0.0, cost=4.0)
        denied = bucket.request(0.0, cost=3.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.3, 0.3, 1.7, 1.7, 1.7]
        first = simulate(TokenBucket(3.0, 2.0), trace)
        second = simulate(TokenBucket(3.0, 2.0), trace)
        self.assertEqual(first, second)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [0.0] * 10)
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 7.5 - 1)

    def test_retry_after_within_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [0.0] * 10)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_window_boundary(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        simulate(limiter, [float(i) for i in range(10)])
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 56.0)
        self.assertFalse(limiter.request(65.0).allowed)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=5.0)
        simulate(limiter, [0.0, 0.0])
        decision = limiter.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -5), (1, float("nan")), ("10", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=limiter, cost=cost), self.assertRaises(ValueError):
                    limiter.request(0.0, cost=cost)

    def test_non_monotonic_trace_rejected_before_any_decision(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=limiter):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 2.0, 1.0])
                self.assertTrue(limiter.request(0.0).allowed)

    def test_backwards_timestamp_on_request(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=limiter), self.assertRaises(ValueError):
                limiter.request(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for ts in (float("nan"), float("inf"), None):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1.0), [0.0, ts])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
