import unittest

from repo_ready.rate_limit_sim_d25o4_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 0.01).allowed)
        # 0.1 s at 10 tokens/s refills exactly one token despite float rounding.
        decision = bucket.request(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4)
        bucket.request(0.0, cost=4)
        denied = bucket.request(1.0, cost=3)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=15 half of the previous window overlaps: 4 * 0.5 = 2 used.
        first = limiter.request(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Estimate is 4 * (1 - e/10); it drops to 3 once e reaches 2.5 s.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # 6 s until the next window, then 2 * (1 - e/10) <= 1 needs e = 5 s.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.5)
        # Window 0 no longer overlaps the sliding window ending at t=2.0.
        decision = limiter.request(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_for_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 3.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, True],
        )
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.7, 1.3, 1.3, 1.4, 2.9]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_rejects_non_positive_parameters(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_cost(self) -> None:
        for bad in (0, -1, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(1.0, 2).request(0.0, cost=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(2, 1.0).request(0.0, cost=bad)

    def test_rejects_non_monotonic_trace_without_mutating(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.request(0.0).remaining, 1.0)

    def test_rejects_non_finite_timestamps(self) -> None:
        for bad in (float("nan"), float("inf"), None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_limiters_reject_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)


if __name__ == "__main__":
    unittest.main()
