import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_160 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        results = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results[:3]], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2, initial=0.0)
        self.assertFalse(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.25).allowed)  # 0.5 tokens only
        decision = bucket.offer(0.5)  # 1.0 token accumulated
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2)
        bucket.offer(0.0)
        bucket.offer(0.0)
        decision = bucket.offer(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(bucket.offer(0.25).allowed)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, initial=0.5)
        decision = bucket.offer(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_allowed_decision_has_zero_retry(self) -> None:
        decision = TokenBucket(rate=1.0, capacity=1).offer(5.0)
        self.assertEqual(decision, Decision(5.0, True, 0.0, 0.0))

    def test_initial_tokens_clamped(self) -> None:
        self.assertEqual(TokenBucket(1.0, 2, initial=10).tokens, 2.0)

    def test_simulate_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate(TokenBucket(rate=1.0, capacity=2), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True, False])
        self.assertEqual(result.allowed_count, 3)
        self.assertEqual(result.denied_count, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in ((0, 1), (-1.0, 1), (math.nan, 1), (math.inf, 1), (1, 0), (1, -2), (True, 1)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_initial(self) -> None:
        for initial in (-1, math.nan, "2"):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1.0, 1, initial=initial)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for cost in (0, -1, 3, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.offer(0.0, cost=cost)

    def test_non_monotonic_and_non_finite_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.offer(5.0)
        with self.assertRaises(ValueError):
            bucket.offer(4.9)
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(1.0, 2).offer(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=10.0)
        results = [limiter.offer(1.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual(results[2].remaining, 0.0)

    def test_window_slides(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(limiter.offer(0.0).allowed)
        self.assertTrue(limiter.offer(5.0).allowed)
        self.assertFalse(limiter.offer(9.0).allowed)
        self.assertTrue(limiter.offer(10.0).allowed)  # t=0 expired from (0, 10]

    def test_retry_after_computation(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.offer(0.0)
        limiter.offer(4.0)
        denied = limiter.offer(6.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 4.0)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(limiter.offer(10.0).allowed)

    def test_remaining_budget(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0)
        self.assertEqual(limiter.offer(0.0).remaining, 2.0)
        self.assertEqual(limiter.offer(0.1).remaining, 1.0)
        # t=0.0 expired; window holds 0.1 and the newly allowed 1.05.
        self.assertEqual(limiter.offer(1.05).remaining, 1.0)

    def test_denied_requests_not_counted(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=10.0)
        self.assertTrue(limiter.offer(0.0).allowed)
        self.assertFalse(limiter.offer(1.0).allowed)
        self.assertFalse(limiter.offer(2.0).allowed)
        self.assertTrue(limiter.offer(10.0).allowed)

    def test_simulate_counts_rejections(self) -> None:
        result = simulate(SlidingWindowCounter(2, 1.0), [0.0, 0.1, 0.2, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertAlmostEqual(result.rejection_rate, 0.25)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, math.inf)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_cost_and_timestamps(self) -> None:
        limiter = SlidingWindowCounter(2, 1.0)
        for cost in (0, 3, 1.5):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                limiter.offer(0.0, cost=cost)
        limiter.offer(3.0)
        with self.assertRaises(ValueError):
            limiter.offer(2.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).offer(math.nan)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_non_monotonic_trace_fails(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0, 2.0, 1.0])

    def test_non_finite_trace_fails(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
