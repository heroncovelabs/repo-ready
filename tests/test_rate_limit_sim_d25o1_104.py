import unittest

from repo_ready.rate_limit_sim_d25o1_104 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_token_deficit_over_rate(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=4)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=3)
        for _ in range(3):
            bucket.allow(0.0)
        now = 0.0
        for _ in range(30):
            now += 1 / 30
            decision = bucket.allow(now, cost=0.1)
            self.assertTrue(decision.allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0, places=9)
        self.assertEqual(bucket.allow(now + 10).remaining, 2.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("inf"), 1), (1, float("nan")), (True, 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)
        bucket = TokenBucket(capacity=2, refill_rate=1)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.allow(float("nan"))

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate=1)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.allow(0.0)
        denied = limiter.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(10.9).allowed)
        self.assertTrue(limiter.allow(11.0).allowed)

    def test_retry_after_within_window_as_previous_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            limiter.allow(5.0)
        self.assertTrue(limiter.allow(12.0).allowed)
        self.assertTrue(limiter.allow(12.0).allowed)
        denied = limiter.allow(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.allow(13.0).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.allow(0.0)
        limiter.allow(0.0)
        self.assertEqual(limiter.allow(5.0).remaining, 1.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, float("inf")), ("3", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).allow(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 5.0)

    def test_non_finite_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1), [0.0, float("inf")])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.5, 1.2, 3.0, 3.0, 3.0, 3.0]
        first = simulate(TokenBucket(capacity=3, refill_rate=2), trace)
        second = simulate(TokenBucket(capacity=3, refill_rate=2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
