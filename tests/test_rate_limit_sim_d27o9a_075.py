import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertAlmostEqual(denied.remaining, 0.5)
        allowed = bucket.request(0.25 + denied.retry_after_s)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0)
        bucket.request(0.0, cost=10.0)
        self.assertAlmostEqual(bucket.request(0.0, cost=3.0).retry_after_s, 0.75)

    def test_refill_precision_over_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=100.0)
        bucket.request(0.0, cost=100.0)
        decision = None
        for step in range(1, 11):
            decision = bucket.request(step * 0.1, cost=0.1)
        assert decision is not None
        # 1 s of refill at 3 tokens/s minus ten 0.1-token requests.
        self.assertAlmostEqual(decision.remaining, 2.0, places=9)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.1, 0.4, 0.4, 1.5, 1.5, 1.5, 1.5]
        first = simulate(TokenBucket(rate_per_s=2.0, capacity=3.0), trace)
        second = simulate(TokenBucket(rate_per_s=2.0, capacity=3.0), trace)
        self.assertEqual(first, second)
        self.assertEqual(first.rejected, 4)
        self.assertAlmostEqual(first.max_retry_after_s, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_deny(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10.0), [5.0] * 11)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.decisions[9].remaining, 0.0)
        self.assertFalse(result.decisions[10].allowed)

    def test_retry_after_crosses_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        denied = limiter.request(5.0)
        # Next window starts at 10; previous weight must drop to 0.9, i.e. t=11.
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertTrue(limiter.request(5.0 + denied.retry_after_s).allowed)

    def test_retry_after_within_window_as_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.request(5.0)
        denied = limiter.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(11.0).allowed)

    def test_previous_window_forgotten_after_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1.0).request(0.0, cost=3.0)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The bucket was untouched, so its full capacity is still available.
        self.assertEqual(bucket.request(0.0).remaining, 0.0)

    def test_non_finite_trace_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_limiter_rejects_backwards_timestamp(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
