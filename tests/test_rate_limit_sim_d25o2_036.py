import unittest

from repo_ready.rate_limit_sim_d25o2_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        # Ten steps of 1s at 0.1 tokens/s accumulate float error near 1.0.
        decisions = [bucket.allow(float(t)) for t in range(1, 11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])
        self.assertAlmostEqual(decisions[4].remaining, 0.5)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 1.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_honours_cost(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4)
        bucket.allow(0.0, cost=4)
        denied = bucket.allow(0.5, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1),
                               (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.allow(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At t=15 the previous window weighs 0.5: estimate 2, so two more fit.
        result = simulate(limiter, [15.0, 15.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # previous=4 must decay to 3: 4 * (1 - e/10) <= 3 at e = 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [8.0, 8.0])
        denied = limiter.allow(9.0)
        # Wait 1s for the next window, then 5s for the count of 2 to decay to 1.
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_idle_windows_clear_history(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        result = simulate(limiter, [5.0, 5.0])
        self.assertTrue(all(d.allowed for d in result.decisions))

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (0.5, 1.0), (1, 0), (1, -1.0),
                              (1, float("nan")), (None, 1.0)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed, so the bucket is still full.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_trace_earlier_than_limiter_clock_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(3.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [2.0])

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
