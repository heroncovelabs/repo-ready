import unittest

from repo_ready.rate_limit_sim_d24a6_281 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        self.assertFalse(bucket.acquire(0.3).allowed)
        self.assertTrue(bucket.acquire(1 / 3).allowed)
        decision = bucket.acquire(0.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 1.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.4)
        self.assertTrue(bucket.acquire(0.1 + decision.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(ts).allowed)
        # At 12.5, 75% of the previous window still counts: 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(ts)
        decision = limiter.acquire(10.0)
        self.assertFalse(decision.allowed)
        # Needs 4 * (1 - f) + 1 <= 4, i.e. f >= 0.25 -> t = 12.5.
        self.assertAlmostEqual(decision.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + decision.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(5.0)
        limiter.acquire(6.0)
        decision = limiter.acquire(7.0)
        self.assertFalse(decision.allowed)
        # Next window starts at 10; needs 2 * (1 - f) + 1 <= 2, f >= 0.5 -> t = 15.
        self.assertAlmostEqual(decision.retry_after_s, 8.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertTrue(limiter.acquire(5.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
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

    def test_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1, 2).acquire(0.0, cost=3)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).acquire(0.0, cost=0)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0], cost=-1)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=3)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # No request from the rejected trace was applied.
        self.assertEqual(bucket.acquire(0.0).remaining, 2.0)

    def test_limiter_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)

    def test_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1), [0.0, float("nan")])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
