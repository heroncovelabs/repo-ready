import math
import unittest

from repo_ready.rate_limit_sim_d24e1_006 import (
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

    def test_refill_precision_with_fractional_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        decisions = [bucket.request(round(0.01 * i, 2)) for i in range(11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 10 + [True])
        self.assertAlmostEqual(decisions[-1].remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_simulation_reports_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 0.5)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 0.25)
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2).request(0.0, cost=3)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2).request(0.0, cost=0)

    def test_non_monotonic_request_raises(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(1.0)
        with self.assertRaises(ValueError):
            bucket.request(0.5)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 the previous window weighs 4 * 0.5 = 2, leaving room for 2.
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        for _ in range(2):
            limiter.request(15.0)
        denied = limiter.request(15.0)
        # Need 4 * (1 - f) + 2 + 1 <= 4, i.e. f >= 0.75 -> t = 17.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(0.25)
        # Next window starts at 1.0; need 2 * (1 - f) + 1 <= 2, i.e. f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.25)
        self.assertFalse(limiter.request(1.4).allowed)
        self.assertTrue(limiter.request(1.5).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (1, math.inf), (None, 1.0)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1.0).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Nothing was consumed before the trace was rejected.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_before_last_request_raises(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_non_finite_trace_and_bad_cost_raise(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0, math.inf])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1), [0.0], cost=-1)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.denied, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.05, 0.3, 0.3, 0.31, 1.2]
        first = simulate(TokenBucket(3.0, 2), trace)
        second = simulate(TokenBucket(3.0, 2), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
