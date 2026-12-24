import math
import unittest

from repo_ready.rate_limit_sim_m23_a06 import (
    Decision,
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
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        trace = [round(0.5 * i, 1) for i in range(1, 20)]
        self.assertTrue(all(not bucket.request(t).allowed for t in trace))
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 2.0)
        self.assertEqual(denied.remaining, 1.0)

    def test_deterministic_across_runs(self) -> None:
        trace = [0.0, 0.0, 0.05, 0.3, 0.3, 0.31, 1.2, 1.2, 1.2]
        first = simulate(TokenBucket(3.0, 2.0), trace)
        second = simulate(TokenBucket(3.0, 2.0), trace)
        self.assertEqual(first, second)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1),
                               (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(1, 2, initial_tokens=-1)
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)

    def test_non_monotonic_request_rejected(self) -> None:
        bucket = TokenBucket(1, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.5, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(limiter.request(5.0).allowed)
        # At t=12.5 the previous window still weighs 0.75 * 4 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        # estimate = 4 * 0.9 = 3.6; need estimate <= 3 -> fraction 0.25 -> t=12.5.
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(3.0)
        # Next window starts at 10; current count 2 must decay to 1 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 12.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_stale_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-1, 1), (1, 0), (1, -1), (math.inf, 1), (False, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(1, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_invalid_trace_values(self) -> None:
        for trace in [[0.0, math.nan], [math.inf], ["1"], [True], "abc", None]:
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), trace)  # type: ignore[arg-type]

    def test_invalid_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0], cost=-1)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_aggregate_stats_and_decision_fields(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [0.0, 0.25, 0.5])
        self.assertEqual(result.decisions[0], Decision(0.0, True, 0.0, 0.0))
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.max_retry_after_s, 0.75)


if __name__ == "__main__":
    unittest.main()
