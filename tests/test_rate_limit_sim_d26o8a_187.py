import math
import unittest

from repo_ready.rate_limit_sim_d26o8a_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

class TestTokenBucket(unittest.TestCase):
    def test_burst_refill_and_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate=2, capacity=3), [0, 0, 0, 0, 0.25, 0.5])
        self.assertEqual(
            [decision.allowed for decision in result.decisions],
            [True, True, True, False, False, True],
        )
        self.assertEqual(
            [decision.remaining_tokens for decision in result.decisions],
            [2, 1, 0, 0, 0.5, 0],
        )
        self.assertEqual(
            [decision.retry_after_s for decision in result.decisions],
            [0, 0, 0, 0.5, 0.25, 0],
        )
        self.assertEqual([d.timestamp for d in result.decisions], [0, 0, 0, 0, 0.25, 0.5])
        self.assertEqual((result.total, result.accepted, result.rejected), (6, 4, 2))
        self.assertAlmostEqual(result.rejection_rate, 1 / 3)

    def test_refill_precision_is_independent_of_intermediate_denials(self) -> None:
        dense = TokenBucket(rate=0.1, capacity=1)
        sparse = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(dense.allow(0).allowed)
        self.assertTrue(sparse.allow(0).allowed)
        for i in range(1, 1000):
            self.assertFalse(dense.allow(i / 100).allowed)
        self.assertEqual(dense.allow(10), sparse.allow(10))
        self.assertFalse(dense.allow(10).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2.5)
        self.assertTrue(bucket.allow(0).allowed)
        self.assertEqual(bucket.allow(100).remaining_tokens, 1.5)
        self.assertEqual(bucket.allow(100).remaining_tokens, 0.5)
        denied = bucket.allow(100)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)

    def test_capacity_below_one_cannot_admit_a_request(self) -> None:
        denied = TokenBucket(rate=1, capacity=0.5).allow(0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining_tokens, 0.5)
        self.assertEqual(denied.retry_after_s, math.inf)

class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_and_retry_across_rollover(self) -> None:
        result = simulate(
            SlidingWindowCounter(limit=4, window_s=10),
            [0, 0, 0, 0, 0, 10, 12.5, 13, 15],
        )
        self.assertEqual(
            [decision.allowed for decision in result.decisions],
            [True, True, True, True, False, False, True, False, True],
        )
        self.assertEqual(
            [decision.retry_after_s for decision in result.decisions],
            [0, 0, 0, 0, 12.5, 2.5, 0, 2, 0],
        )
        self.assertAlmostEqual(result.decisions[7].remaining_tokens, 0.2)
        self.assertEqual(result.rejected, 3)

    def test_partial_previous_window_decays(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=8)
        self.assertTrue(counter.allow(7).allowed)
        self.assertTrue(counter.allow(7).allowed)
        self.assertEqual(counter.allow(8).remaining_tokens, 0)
        denied = counter.allow(8)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 4)
        self.assertTrue(counter.allow(12).allowed)

    def test_skipped_windows_discard_stale_usage(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10)
        self.assertTrue(counter.allow(-1).allowed)
        self.assertFalse(counter.allow(0).allowed)
        self.assertTrue(counter.allow(20).allowed)

class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for invalid in (0, -1, math.inf, -math.inf, math.nan, True, "1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=invalid, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1, capacity=invalid)

    def test_invalid_sliding_window_parameters(self) -> None:
        for invalid in (0, -1, math.inf, math.nan, True, "1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=invalid, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=invalid)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1.5, window_s=1)

    def test_invalid_trace_never_spends_quota_or_advances_time(self) -> None:
        for invalid in (1.5, math.nan, math.inf, -math.inf, True, "3"):
            for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 10)):
                with self.subTest(invalid=invalid, limiter=type(limiter).__name__):
                    with self.assertRaises(ValueError):
                        simulate(limiter, iter([2, invalid]))
                    self.assertTrue(limiter.allow(1).allowed)

    def test_timestamp_validation_uses_existing_state(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 10)):
            with self.subTest(limiter=type(limiter).__name__):
                self.assertTrue(limiter.allow(2).allowed)
                with self.assertRaises(ValueError):
                    simulate(limiter, [1, 3])
                with self.assertRaises(ValueError):
                    limiter.allow(1)
                with self.assertRaises(ValueError):
                    limiter.allow(math.nan)
                self.assertFalse(limiter.allow(2).allowed)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual((result.total, result.accepted, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)
