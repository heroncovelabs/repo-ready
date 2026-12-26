import unittest

from repo_ready.rate_limit_sim_d26o8b_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        decision = bucket.request(0.05)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        decision = bucket.request(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (1 - 0.3) / 3.0)
        self.assertFalse(bucket.request(0.1 + denied.retry_after_s - 1e-3).allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_weighted_cost_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4)
        bucket.request(0.0, cost=3)
        denied = bucket.request(0.0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf"))]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket("1", 1)  # type: ignore[arg-type]
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 the previous window still overlaps by half: 4 * 0.5 = 2.
        first = limiter.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        self.assertTrue(limiter.request(11.0).allowed)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 + 1 <= 5  ->  e >= 2.5, so retry at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * (1 - e/10) + 1 <= 2  ->  e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.0).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (True, 1), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_applying(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.2, 0.9, 1.5, 1.5, 1.5]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)
        self.assertGreater(first.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
