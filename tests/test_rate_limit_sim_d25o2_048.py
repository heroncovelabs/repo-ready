import unittest

from repo_ready.rate_limit_sim_d25o2_048 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True] * 5 + [False] * 2,
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        for _ in range(3):
            bucket.acquire(0.0)
        self.assertFalse(bucket.acquire(0.05).allowed)
        decision = bucket.acquire(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertAlmostEqual(bucket.acquire(0.25).remaining, 0.5)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100.0, capacity=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        self.assertTrue(bucket.acquire(1.0).allowed)
        denied = bucket.acquire(1.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.acquire(1.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1).acquire(0.0)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 0.0))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.acquire(t).allowed)
        # At 12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.acquire(t)
        limiter.acquire(12.5)
        denied = limiter.acquire(12.5)
        # Needs 4 * (1 - f) + 1 + 1 <= 4, i.e. f >= 0.5 -> t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(4.0)
        limiter.acquire(5.0)
        denied = limiter.acquire(6.0)
        # Next window starts at 10; needs 2 * (1 - g) + 1 <= 2, i.e. g >= 0.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(5.0), Decision(5.0, True, 0.0, 0.0))


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=2), [0.0, 0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.7, 1.7, 1.7, 3.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_parameters(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1, 1),
            (float("nan"), 1),
            (float("inf"), 1),
            (1, 0),
            (1, -2),
            (1, 0.5),
            (True, 1),
            ("1", 1),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_sliding_window_rejects_bad_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (0.5, 1), (1, 0), (1, -1), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in (-1.0, float("nan"), float("inf"), None, "0"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [bad])

    def test_acquire_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)


if __name__ == "__main__":
    unittest.main()
