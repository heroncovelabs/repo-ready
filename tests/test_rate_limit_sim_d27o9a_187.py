import unittest

from repo_ready.rate_limit_sim_d27o9a_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0, initial_tokens=0.0)
        self.assertFalse(bucket.acquire(0.0).allowed)
        decision = bucket.acquire(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertAlmostEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        self.assertTrue(bucket.acquire(1.0).allowed)
        denied = bucket.acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(1.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0, initial_tokens=1.0)
        denied = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2.0, initial_tokens=3.0)
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.acquire(0.0, cost=0.0)

    def test_non_monotonic_timestamp_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        # State is unchanged: the bucket is still empty at t=5.
        self.assertFalse(bucket.acquire(5.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(t).allowed)
        # At t=15 the previous window counts 4 * 0.5 = 2.
        first = limiter.acquire(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        limiter.acquire(15.0)
        limiter.acquire(15.0)
        denied = limiter.acquire(15.0)
        # Need 4 * (1 - f) + 2 + 1 <= 4, i.e. f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(4.0)
        denied = limiter.acquire(6.0)
        # Next window starts at 10; need 2 * (1 - f) + 1 <= 2, i.e. f >= 0.5 -> t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.0).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.acquire(0.0).allowed)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1.0), (1, float("nan")), ("3", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).acquire(0.0, cost=3.0)

    def test_non_monotonic_timestamp_fails_closed(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        limiter.acquire(3.0)
        with self.assertRaises(ValueError):
            limiter.acquire(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, False, True, True, False],
        )
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 4)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 1.2, 1.3, 3.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_invalid_trace_fails_closed_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        for trace in ([0.0, 2.0, 1.0], [0.0, float("nan")], [-1.0], [0.0, "1"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
        # No request from the rejected traces consumed the bucket's token.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [0.0], cost=-1.0)


if __name__ == "__main__":
    unittest.main()
