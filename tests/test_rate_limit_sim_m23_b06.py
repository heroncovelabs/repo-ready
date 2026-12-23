import unittest
from math import inf, nan

from repo_ready.rate_limit_sim_m23_b06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)

class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_and_rejection_stats(self) -> None:
        result = simulate_trace(TokenBucket(capacity=2, refill_rate=2), [0, 0, 0, 0.5])
        self.assertEqual(
            result.decisions,
            (
                Decision(True, 0, 1),
                Decision(True, 0, 0),
                Decision(False, 0.5, 0),
                Decision(True, 0, 0),
            ),
        )
        self.assertEqual((result.total, result.accepted, result.rejected), (4, 3, 1))
        self.assertEqual(result.rejection_rate, 0.25)

    def test_fractional_refill_at_quota_boundary(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=10)
        self.assertTrue(bucket.allow(0).allowed)
        for step in range(1, 10):
            with self.subTest(step=step):
                decision = bucket.allow(step / 100)
                self.assertFalse(decision.allowed)
                self.assertAlmostEqual(decision.remaining_tokens, step / 10)
                self.assertAlmostEqual(decision.retry_after_s, (10 - step) / 100)
        self.assertEqual(bucket.allow(0.1), Decision(True, 0, 0))
        self.assertEqual(bucket.allow(100), Decision(True, 0, 0))

    def test_capacity_below_one_cannot_admit_a_request(self) -> None:
        bucket = TokenBucket(capacity=0.5, refill_rate=1)
        self.assertEqual(bucket.allow(0), Decision(False, inf, 0.5))
        self.assertEqual(bucket.allow(10), Decision(False, inf, 0.5))

class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_and_weighted_retry_across_boundary(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        result = simulate_trace(counter, [0, 0, 0, 0, 0, 10, 11.25, 12.5])
        self.assertEqual(
            result.decisions,
            (
                Decision(True, 0, 3),
                Decision(True, 0, 2),
                Decision(True, 0, 1),
                Decision(True, 0, 0),
                Decision(False, 12.5, 0),
                Decision(False, 2.5, 0),
                Decision(False, 1.25, 0.5),
                Decision(True, 0, 0),
            ),
        )
        self.assertEqual((result.accepted, result.rejected), (5, 3))

    def test_idle_windows_discard_old_counts(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5)
        self.assertTrue(counter.allow(1).allowed)
        self.assertEqual(counter.allow(4), Decision(False, 6, 0))
        self.assertEqual(counter.allow(10), Decision(True, 0, 0))

class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for value in (0, -1, nan, inf, -inf, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=value, refill_rate=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate=value)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=value, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=value)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1.5, window_s=1)

    def test_invalid_trace_leaves_state_unchanged(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            for trace in ([1, 0], [1, nan], [1, inf], [1, -inf]):
                with self.subTest(limiter=type(limiter).__name__, trace=trace):
                    with self.assertRaises(ValueError):
                        simulate_trace(limiter, iter(trace))
            self.assertEqual(limiter.allow(0), Decision(True, 0, 0))
            with self.assertRaises(ValueError):
                limiter.allow(-1)
            with self.assertRaises(ValueError):
                simulate_trace(limiter, [-1, 1])
            self.assertFalse(limiter.allow(0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual((result.total, result.accepted, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

if __name__ == "__main__":
    unittest.main()
