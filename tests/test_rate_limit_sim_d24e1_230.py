import math
import unittest

from repo_ready.rate_limit_sim_d24e1_230 import SlidingWindowCounter, TokenBucket, simulate


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertEqual(result.max_retry_after_s, 0.5)

    def test_retry_after_is_exact_wait_for_missing_tokens(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        denied = bucket.request(0.125, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        self.assertEqual(denied.retry_after_s, 0.375)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s, cost=2.0).allowed)

    def test_refill_precision_with_accumulated_float_steps(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        now = 0.0
        for _ in range(100):
            now += 0.1
        self.assertNotEqual(now, 10.0)
        decision = bucket.request(now)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        bucket.request(0.5)
        self.assertTrue(bucket.request(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(1.0)
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.0)
        self.assertFalse(limiter.request(10.5).allowed)
        allowed = limiter.request(1.0 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_retry_after_when_previous_window_weight_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        self.assertTrue(limiter.request(12.0).allowed)
        self.assertTrue(limiter.request(12.0).allowed)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(2.0).remaining, 1.0)


class TestInvalidInputs(unittest.TestCase):
    def test_rejects_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, math.inf, math.nan, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_rejects_invalid_cost(self) -> None:
        for limiter in (TokenBucket(rate=1.0, capacity=2.0), SlidingWindowCounter(limit=2, window_s=1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (0.0, -1.0, 3.0):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=bad)

    def test_rejects_non_monotonic_timestamps(self) -> None:
        for limiter in (TokenBucket(rate=1.0, capacity=2.0), SlidingWindowCounter(limit=2, window_s=1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)
                with self.assertRaises(ValueError):
                    limiter.request(math.nan)

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, 1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(bucket, [(0.0, 1.0), (1.0, 5.0)])
        with self.assertRaises(ValueError):
            simulate(bucket, [(0.0, 1.0, 2.0)])
        self.assertEqual(simulate(bucket, [0.0, 0.0]).allowed, 2)

    def test_empty_trace_has_zero_stats(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


if __name__ == "__main__":
    unittest.main()
