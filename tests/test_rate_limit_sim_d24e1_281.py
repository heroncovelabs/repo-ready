import unittest

from repo_ready.rate_limit_sim_d24e1_281 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=10)
        bucket.check(0.0)
        bucket.check(0.0)
        self.assertFalse(bucket.check(0.05).allowed)
        self.assertAlmostEqual(bucket.check(0.05).remaining, 0.5)
        decision = bucket.check(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=1)
        bucket.check(0.0)
        self.assertEqual(bucket.check(100.0).remaining, 2)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=4)
        bucket.check(0.0)
        denied = bucket.check(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(capacity=1, refill_rate=1).check(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.check(t)
        # At t=15 the previous window still weighs 4 * 0.5 = 2.
        decision = limiter.check(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.check(0.0)
        limiter.check(0.0)
        denied = limiter.check(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous weight 2 * (1 - e/10) <= 1 at e=5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.check(14.9).allowed)
        self.assertTrue(limiter.check(4.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.check(0.0)
        limiter.check(0.0)
        limiter.check(10.0)
        denied = limiter.check(12.0)
        self.assertFalse(denied.allowed)
        # Need 2 * (1 - e/10) + 1 <= 2, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 3.0)
        self.assertTrue(limiter.check(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.check(0.0)
        self.assertTrue(limiter.check(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate=2), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.stats.max_retry_after_s, 0.5)

    def test_non_monotonic_trace_rejected_before_state_changes(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2)

    def test_limiter_rejects_backwards_time(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            limiter.check(5.0)
            with self.assertRaises(ValueError):
                limiter.check(4.0)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", True):
            with self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), [bad])


class TestInvalidParameters(unittest.TestCase):
    def test_invalid_token_bucket(self) -> None:
        cases = (
            (0, 1), (-1, 1), (0.5, 1), (True, 1),
            (1, 0), (1, -2), (1, float("inf")), (1, float("nan")),
        )
        for capacity, rate in cases:
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                TokenBucket(capacity, rate)

    def test_invalid_sliding_window(self) -> None:
        for limit, window in ((0, 1), (-3, 1), (1, 0), (1, -1), (1, float("inf")), ("2", 1)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)


if __name__ == "__main__":
    unittest.main()
