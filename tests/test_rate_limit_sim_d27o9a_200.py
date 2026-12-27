import unittest
from math import inf, nan

from repo_ready.rate_limit_sim_d27o9a_200 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)

class TestTokenBucket(unittest.TestCase):
    def test_burst_refill_and_rejection_stats(self) -> None:
        result = simulate_trace(TokenBucket(capacity=3, refill_rate=2), [
            0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 5.0,
        ])

        self.assertEqual(result.decisions, (
            Decision(0.0, True, 0.0, 2.0),
            Decision(0.0, True, 0.0, 1.0),
            Decision(0.0, True, 0.0, 0.0),
            Decision(0.0, False, 0.5, 0.0),
            Decision(0.25, False, 0.25, 0.5),
            Decision(0.5, True, 0.0, 0.0),
            Decision(5.0, True, 0.0, 2.0),
        ))
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_fractional_refills_accumulate_to_exact_threshold(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=10)

        self.assertTrue(bucket.allow(0.2).allowed)
        for step in range(21, 30):
            decision = bucket.allow(step / 100)
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining_tokens, (step - 20) / 10)
            self.assertAlmostEqual(decision.retry_after_s, (30 - step) / 100)
        self.assertEqual(bucket.allow(0.3), Decision(0.3, True, 0.0, 0.0))

    def test_subunit_capacity_cannot_serve_a_unit_request(self) -> None:
        bucket = TokenBucket(capacity=0.5, refill_rate=2)
        self.assertEqual(bucket.allow(1.0), Decision(1.0, False, inf, 0.5))
        self.assertEqual(bucket.allow(10.0), Decision(10.0, False, inf, 0.5))

class TestSlidingWindowCounter(unittest.TestCase):
    def test_retry_across_boundary_and_within_next_window(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=2, window_s=10), [
            0.0, 0.0, 0.0, 10.0, 12.5, 15.0,
        ])

        self.assertEqual(result.decisions, (
            Decision(0.0, True, 0.0, 1.0),
            Decision(0.0, True, 0.0, 0.0),
            Decision(0.0, False, 15.0, 0.0),
            Decision(10.0, False, 5.0, 0.0),
            Decision(12.5, False, 2.5, 0.5),
            Decision(15.0, True, 0.0, 0.0),
        ))
        self.assertEqual(result.rejected, 3)
        self.assertEqual(result.rejection_rate, 0.5)

    def test_retry_when_both_windows_have_accepted_requests(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        self.assertTrue(limiter.allow(9.0).allowed)
        self.assertTrue(limiter.allow(11.0).allowed)
        self.assertEqual(limiter.allow(15.0), Decision(15.0, False, 5.0, 0.5))
        self.assertEqual(limiter.allow(20.0), Decision(20.0, True, 0.0, 0.0))

    def test_idle_windows_discard_stale_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=0.1)
        self.assertTrue(limiter.allow(0.1).allowed)
        self.assertEqual(limiter.allow(0.2), Decision(0.2, False, 0.1, 0.0))
        self.assertEqual(limiter.allow(0.3), Decision(0.3, True, 0.0, 0.0))
        self.assertEqual(limiter.allow(0.5), Decision(0.5, True, 0.0, 0.0))

class TestInputValidation(unittest.TestCase):
    def test_invalid_configuration(self) -> None:
        for value in (0, -1, inf, -inf, nan, True, "1"):
            for constructor, args in (
                (TokenBucket, (value, 1)),
                (TokenBucket, (1, value)),
                (SlidingWindowCounter, (value, 1)),
                (SlidingWindowCounter, (1, value)),
            ):
                with self.subTest(constructor=constructor, args=args):
                    with self.assertRaises(ValueError):
                        constructor(*args)

        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1.5, window_s=1)

    def test_invalid_trace_does_not_consume_quota(self) -> None:
        for constructor in (TokenBucket, SlidingWindowCounter):
            for trace in (
                [1.0, 0.0],
                [1.0, nan],
                [1.0, inf],
                [1.0, -inf],
                [1.0, "2"],
                [1.0, False],
            ):
                with self.subTest(constructor=constructor, trace=trace):
                    limiter = constructor(1, 1)
                    with self.assertRaises(ValueError):
                        simulate_trace(limiter, iter(trace))
                    self.assertTrue(limiter.allow(1.0).allowed)

    def test_reject_timestamps_before_last_request_without_changing_state(self) -> None:
        for constructor in (TokenBucket, SlidingWindowCounter):
            with self.subTest(constructor=constructor):
                limiter = constructor(1, 1)
                self.assertTrue(limiter.allow(2.0).allowed)
                with self.assertRaises(ValueError):
                    simulate_trace(limiter, [1.0, 3.0])
                with self.assertRaises(ValueError):
                    limiter.allow(1.0)
                with self.assertRaises(ValueError):
                    limiter.allow(nan)
                self.assertFalse(limiter.allow(2.0).allowed)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1, 1), [])
        self.assertEqual(result, SimulationResult((), 0))
        self.assertEqual(result.total, 0)
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejection_rate, 0.0)
