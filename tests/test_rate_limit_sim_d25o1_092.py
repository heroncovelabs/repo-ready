import unittest

from repo_ready.rate_limit_sim_d25o1_092 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), [0.0] * 5)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (5, 3, 2))
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.05)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.allow(0.1).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=5.0, capacity=2)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 1.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).allow(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (float("nan"), 1), (float("inf"), 1),
                               (1, 0), (1, -2), (1, 0.5), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0), [0.0, 0.1, 0.2])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [1.0, 0.0, 0.0])

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            limiter.allow(0.5)
        # At 1.5 the previous window still weighs 4 * 0.5 = 2 requests.
        decisions = [limiter.allow(1.5) for _ in range(3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertAlmostEqual(decisions[0].remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            limiter.allow(0.5)
        limiter.allow(1.5)
        limiter.allow(1.5)
        denied = limiter.allow(1.5)
        # Need 4 * (1 - e) + 2 + 1 <= 4, so e >= 0.75 -> retry at 1.75.
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(limiter.allow(1.5 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(1.0)
        limiter.allow(2.0)
        denied = limiter.allow(3.0)
        # Next window weights 2 * (1 - e/10) + 1 <= 2, so e >= 5 -> retry at 15.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertTrue(limiter.allow(3.0 + denied.retry_after_s).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0),
                              (1, 0), (1, -1.0), (1, float("nan")), (1, float("inf"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, False, True])
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.4, 0.9, 1.3, 1.3, 2.7]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter was untouched, so it is still full.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in [float("nan"), float("inf"), "1.0", None]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
