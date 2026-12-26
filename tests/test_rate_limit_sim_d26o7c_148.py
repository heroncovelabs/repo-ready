import unittest

from repo_ready.rate_limit_sim_d26o7c_148 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=2), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=0.1)
        simulate(bucket, [0.0] * 10)
        denied = bucket.acquire(3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.3, places=12)
        self.assertAlmostEqual(denied.retry_after_s, 7.0, places=9)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=1)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.acquire(1.0)
        bucket.acquire(1.0)
        denied = bucket.acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertFalse(bucket.acquire(1.2).allowed)
        self.assertTrue(bucket.acquire(1.0 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(capacity=4, refill_rate_per_s=2)
        bucket.acquire(0.0, cost=4)
        self.assertAlmostEqual(bucket.acquire(0.0, cost=3).retry_after_s, 1.5)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        bucket.acquire(0.0)
        bucket.acquire(0.5)
        self.assertTrue(bucket.acquire(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10), [5.0] * 11)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.decisions[-1].remaining, 0)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        decisions = simulate(limiter, [5.0] * 11).decisions
        self.assertAlmostEqual(decisions[-1].retry_after_s, 6.0)
        self.assertFalse(limiter.acquire(10.5).allowed)
        self.assertTrue(limiter.acquire(11.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [9.0] * 10)
        self.assertTrue(limiter.acquire(12.0).allowed)
        self.assertTrue(limiter.acquire(12.0).allowed)
        denied = limiter.acquire(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.acquire(12.0 + denied.retry_after_s).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1)
        simulate(limiter, [0.0] * 4)
        decision = limiter.acquire(1.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_gap_longer_than_window_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.acquire(2.0).remaining, 1)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, False, True, False, False],
        )
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 5)
        self.assertAlmostEqual(result.rejection_rate, 5 / 8)
        self.assertEqual(result.max_consecutive_rejections, 3)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 2.0, 2.0, 2.05]
        first = simulate(SlidingWindowCounter(3, 1), trace)
        second = simulate(SlidingWindowCounter(3, 1), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("inf"), 1),
                               (1, float("nan")), (True, 1), ("5", 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, float("inf"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        for cost in (0, -1, 3, float("nan")):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)
        self.assertEqual(bucket.acquire(0.0).remaining, 1)

    def test_non_monotonic_trace_rejected_before_mutation(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.acquire(0.0).remaining, 1)

    def test_backwards_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(2, 1), [0.0, bad])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
