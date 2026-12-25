import unittest

from repo_ready.rate_limit_sim_d25o5_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=10, initial_tokens=0)
        # 0.1 s steps accumulate float error; 100 steps refill exactly one token.
        decisions = [bucket.request(i * 0.1) for i in range(101)]
        self.assertTrue(all(not d.allowed for d in decisions[:-1]))
        self.assertTrue(decisions[-1].allowed)
        self.assertAlmostEqual(decisions[-1].remaining, 0.0, places=9)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_exact_and_honoured(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, (2 - 0.4) / 4.0)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1),
                               (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 5), [0.0, 2.0, 1.0])


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])
        self.assertEqual(result.rejected, 1)
        # Current window full: wait until next window decays 3 -> 2, i.e. t=10 + 10/3.
        self.assertAlmostEqual(result.decisions[-1].retry_after_s, 10 + 10 / 3 - 1.0)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        denied = limiter.request(12.5)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 1 + 1 <= 4  ->  f = 0.5  ->  t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_gap_longer_than_two_windows_resets(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        limiter.request(0.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_honoured_for_full_window(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=0.3)
        for _ in range(3):
            limiter.request(0.1)
        denied = limiter.request(0.2)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0)
        self.assertFalse(limiter.request(0.2 + denied.retry_after_s * 0.99).allowed)
        self.assertTrue(limiter.request(0.2 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, -1), (None, 1), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        limiter = SlidingWindowCounter(2, 1)
        with self.assertRaises(ValueError):
            limiter.request(0.0, cost=-1)
        with self.assertRaises(ValueError):
            limiter.request(0.0, cost=5)

    def test_non_monotonic_trace_rejected(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.request(3.0)
        with self.assertRaises(ValueError):
            limiter.request(2.9)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 0.75, 2.0, 2.0, 2.0, 2.0]
        first = simulate(TokenBucket(2.0, 3), trace)
        second = simulate(TokenBucket(2.0, 3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
