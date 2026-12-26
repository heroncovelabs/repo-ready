import unittest

from repo_ready.rate_limit_sim_d25o6b_012 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        decision = bucket.allow(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)
        decision = bucket.allow(0.25)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5, places=9)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=3)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(1000.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.allow(0.0)
        bucket.allow(0.5)
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_invalid_parameters(self) -> None:
        cases = [
            (0, 1), (-1, 1), (1, 0), (1, -2),
            (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1),
        ]
        for rate, capacity in cases:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost)

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=12.5 the previous window still overlaps 75%: 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        limiter.allow(12.5)
        denied = limiter.allow(12.5)
        # Need 4 * (1 - e/10) + 1 + 1 <= 4, i.e. e >= 5, so wait 2.5s.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(8.0)
        limiter.allow(8.0)
        denied = limiter.allow(8.0)
        # 2s to the boundary, then 2 * (1 - x/10) + 1 <= 2 needs x = 5.
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(8.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        decision = limiter.allow(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (float("nan"), 1), (None, 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_backwards_timestamp_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.allow(3.0)
        with self.assertRaises(ValueError):
            limiter.allow(2.0)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_without_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)
        self.assertIsNone(bucket.last_timestamp)

    def test_trace_before_limiter_time_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.allow(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0, 6.0])

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (-1.0, float("nan"), float("inf"), "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        second = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual(first, second)
        self.assertEqual(
            [d.allowed for d in first.decisions],
            [True, True, True, False, True, False, True, True, False, False],
        )


if __name__ == "__main__":
    unittest.main()
