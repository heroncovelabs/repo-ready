import math
import unittest

from repo_ready.rate_limit_sim_m23_d06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=2), [0.0] * 7)
        allowed = [decision.allowed for decision in result.decisions]
        self.assertEqual(allowed, [True] * 5 + [False] * 2)
        self.assertEqual(
            [decision.remaining for decision in result.decisions[:5]],
            [4.0, 3.0, 2.0, 1.0, 0.0],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate_per_s=2)
        for _ in range(5):
            bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(0.0 + denied.retry_after_s).allowed)

    def test_retry_after_accounts_for_cost(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=4, initial_tokens=1)
        decision = bucket.request(0.0, cost=3)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)
        self.assertEqual(decision.remaining, 1.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1, initial_tokens=0)
        self.assertAlmostEqual(bucket.request(0.0).retry_after_s, 10.0)
        early = bucket.request(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_with_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1, initial_tokens=0)
        decisions = [bucket.request(step * 0.1) for step in range(101)]
        self.assertEqual(sum(decision.allowed for decision in decisions), 1)
        self.assertTrue(decisions[-1].allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=1)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1),
                               (1, math.inf), (True, 1), ("5", 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)
        with self.assertRaises(ValueError):
            TokenBucket(2, 1, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(2, 1).request(0.0, cost=3)
        with self.assertRaises(ValueError):
            TokenBucket(2, 1).request(0.0, cost=0)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0] * 5)
        self.assertEqual(
            [decision.allowed for decision in result.decisions],
            [True, True, True, False, False],
        )
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.stats.denied, 2)

    def test_previous_window_weighting_and_retry_after(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        for _ in range(10):
            self.assertTrue(limiter.request(5.0).allowed)
        first = limiter.request(12.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        self.assertTrue(limiter.request(12.0).allowed)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.request(12.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(1.0)
        limiter.request(1.0)
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 14.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(0.0)
        decision = limiter.request(2.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-3, 1), (1, math.nan), (None, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=5)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before any request is applied.
        self.assertEqual(bucket.request(0.0).remaining, 4.0)

    def test_invalid_trace_values(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1)
        for trace in ([0.0, math.nan], [math.inf], ["1"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(limiter, trace)
        with self.assertRaises(ValueError):
            simulate(limiter, [0.0, 1.0], costs=[1.0])
        with self.assertRaises(ValueError):
            simulate(limiter, [0.0], costs=[-1.0])

    def test_costs_and_stats(self) -> None:
        result = simulate(
            TokenBucket(capacity=4, refill_rate_per_s=1),
            [0.0, 0.0, 1.0],
            costs=[3, 2, 2],
        )
        self.assertEqual(
            [decision.allowed for decision in result.decisions], [True, False, True]
        )
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.stats.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.stats.rejection_rate, 1 / 3)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate_per_s=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
