import unittest
from math import inf, nan

from repo_ready.rate_limit_sim_d25o5_060 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)

class TestTokenBucket(unittest.TestCase):
    def test_burst_and_refill_are_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate=2)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 20.0])

        self.assertEqual(
            [decision.allowed for decision in result.decisions],
            [True, True, True, False, False, True, True],
        )
        self.assertEqual(
            [decision.remaining_tokens for decision in result.decisions],
            [2.0, 1.0, 0.0, 0.0, 0.5, 0.0, 2.0],
        )
        self.assertEqual(
            [decision.retry_after_s for decision in result.decisions],
            [0.0, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0],
        )
        self.assertEqual(result.total_requests, 7)
        self.assertEqual(result.allowed_requests, 5)
        self.assertEqual(result.rejected_requests, 2)
        self.assertEqual(result.rejection_rate, 2 / 7)

    def test_decimal_refill_reaches_exact_boundary_after_multiple_denials(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate=2.5)
        result = simulate_trace(bucket, [0.1, 0.2, 0.3, 0.4, 0.5])

        self.assertEqual(
            result.decisions,
            (
                Decision(0.1, True, 0.0, 0.0),
                Decision(0.2, False, 0.3, 0.25),
                Decision(0.3, False, 0.2, 0.5),
                Decision(0.4, False, 0.1, 0.75),
                Decision(0.5, True, 0.0, 0.0),
            ),
        )

    def test_capacity_below_one_cannot_serve_a_unit_request(self) -> None:
        bucket = TokenBucket(capacity=0.5, refill_rate=2)
        self.assertEqual(bucket.allow(0.0), Decision(0.0, False, inf, 0.5))
        self.assertEqual(bucket.allow(10.0), Decision(10.0, False, inf, 0.5))

class TestSlidingWindowCounter(unittest.TestCase):
    def test_full_window_retry_includes_rollover_and_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        result = simulate_trace(limiter, [0.0, 0.0, 0.0, 0.0, 1.0, 10.0, 12.5])

        self.assertEqual(
            [decision.allowed for decision in result.decisions],
            [True, True, True, True, False, False, True],
        )
        self.assertEqual(result.decisions[4], Decision(1.0, False, 11.5, 0.0))
        self.assertEqual(result.decisions[5], Decision(10.0, False, 2.5, 0.0))
        self.assertEqual(result.decisions[6], Decision(12.5, True, 0.0, 0.0))
        self.assertEqual(result.rejected_requests, 2)
        self.assertEqual(result.rejection_rate, 2 / 7)

    def test_weighted_previous_window_and_fractional_headroom(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        result = simulate_trace(limiter, [0.0, 0.0, 10.0, 10.0, 12.5, 15.0])

        self.assertEqual(result.decisions[4], Decision(12.5, False, 2.5, 0.5))
        self.assertEqual(result.decisions[5], Decision(15.0, True, 0.0, 0.0))

    def test_retry_at_next_boundary_when_only_previous_count_blocks(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        simulate_trace(limiter, [0.0, 10.0])
        self.assertEqual(limiter.allow(15.0), Decision(15.0, False, 5.0, 0.5))
        self.assertEqual(limiter.allow(20.0), Decision(20.0, True, 0.0, 0.0))

    def test_skipping_an_entire_window_discards_both_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=10)
        self.assertTrue(limiter.allow(5.0).allowed)
        self.assertEqual(limiter.allow(20.0), Decision(20.0, True, 0.0, 0.0))

class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for value in (0, -1, nan, inf, -inf, True, "1"):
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

    def test_invalid_trace_does_not_consume_quota_or_advance_time(self) -> None:
        for make_limiter in (lambda: TokenBucket(2, 1), lambda: SlidingWindowCounter(2, 10)):
            for invalid_tail in (0.0, nan, inf, -inf, "2", True):
                limiter = make_limiter()
                with self.subTest(limiter=type(limiter).__name__, tail=invalid_tail):
                    self.assertTrue(limiter.allow(0.0).allowed)
                    with self.assertRaises(ValueError):
                        simulate_trace(limiter, iter([1.0, invalid_tail]))
                    self.assertEqual(limiter.allow(0.0), Decision(0.0, True, 0.0, 0.0))
                    self.assertFalse(limiter.allow(0.0).allowed)

    def test_existing_timestamp_applies_to_direct_requests_and_traces(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                self.assertTrue(limiter.allow(2.0).allowed)
                with self.assertRaises(ValueError):
                    limiter.allow(1.0)
                with self.assertRaises(ValueError):
                    simulate_trace(limiter, [1.0])
                self.assertFalse(limiter.allow(2.0).allowed)

    def test_empty_trace_has_zero_counts_and_rejection_rate(self) -> None:
        result = simulate_trace(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.total_requests, 0)
        self.assertEqual(result.allowed_requests, 0)
        self.assertEqual(result.rejected_requests, 0)
        self.assertEqual(result.rejection_rate, 0.0)

if __name__ == "__main__":
    unittest.main()
