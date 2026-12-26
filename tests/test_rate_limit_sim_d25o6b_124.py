import math
import unittest

from repo_ready.rate_limit_sim_d25o6b_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0, initial_tokens=0.0)
        denied = bucket.acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(bucket.acquire(1.49, cost=3.0).allowed)
        allowed = bucket.acquire(1.5, cost=3.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_partial_refill_shortens_retry_after(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0, initial_tokens=0.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.4)
        self.assertAlmostEqual(decision.retry_after_s, 0.15)

    def test_refill_precision_with_inexact_floats(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1.0, initial_tokens=0.0)
        for timestamp in (0.0, 3.0, 6.0, 9.0):
            self.assertFalse(bucket.acquire(timestamp).allowed)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(1000.0).remaining, 2.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.acquire(1.0)
        self.assertTrue(bucket.acquire(1.0).allowed)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in ((0, 1), (-1, 1), (1, 0), (1, -2), (math.inf, 1), (math.nan, 1), (True, 1), ("1", 1)):
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=capacity)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, initial_tokens=2.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, initial_tokens=-0.5)

    def test_invalid_requests_raise(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 3.0):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.acquire(0.0, cost=cost)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        with self.assertRaises(ValueError):
            bucket.acquire(math.nan)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_retry_after_waits_for_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(limiter.acquire(5.0).allowed)
        denied = limiter.acquire(5.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertFalse(limiter.acquire(10.9).allowed)
        self.assertTrue(limiter.acquire(11.0).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(0.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.acquire(11.0).allowed)

    def test_previous_window_weight_decays_linearly(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(9.0)
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 4.0)

    def test_skipped_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.acquire(0.0)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(2.0).remaining, 1.0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window_s in ((0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (1, math.inf)):
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window_s)
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            limiter.acquire(0.0, cost=3.0)
        limiter.acquire(2.0)
        with self.assertRaises(ValueError):
            limiter.acquire(1.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_for_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, (0.0, 2.0), 1.0, (1.0, 2.0), 3.0]
        result = simulate(TokenBucket(rate=1.0, capacity=3.0), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, True, False, True])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_malformed_trace_entries_raise(self) -> None:
        for trace in ([(0.0, 1.0, 2.0)], [(0.0, 0.0)], [math.inf], ["0"]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(rate=1.0, capacity=1.0), trace)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
