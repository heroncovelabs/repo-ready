import math
import unittest

from repo_ready.rate_limit_sim_m23_a06 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTest(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(5, 1.0), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(1, 0.1)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(9.999).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_fractional_refill_accumulates(self) -> None:
        bucket = TokenBucket(2, 4.0)
        bucket.allow(0.0, cost=2)
        decision = bucket.allow(0.125, cost=0.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(3, 1.0)
        bucket.allow(0.0)
        decision = bucket.allow(100.0)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(2, 0.5)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.allow(1.0 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).allow(0.0).retry_after_s, 0.0)


class SlidingWindowCounterTest(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(3, 10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, True, False]
        )
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(4, 10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=12.5, previous window weight is 0.75: estimate 3, one slot free.
        first = limiter.allow(12.5)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10.0)
        for _ in range(4):
            limiter.allow(5.0)
        limiter.allow(12.5)
        denied = limiter.allow(12.5)
        # Needs previous weight <= 2/4, i.e. elapsed >= 5 s into the window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(2, 10.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(4.0)
        # Next window starts at 10; previous weight must drop to 1/2 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.allow(0.0)
        self.assertTrue(limiter.allow(2.0).allowed)


class SimulateTest(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(2, 1.0), [0.0, 0.0, 0.0, 0.0, 2.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertIsInstance(result.decisions[0], Decision)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate), (0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 1.7, 1.7, 1.7, 3.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(2, 1.0)
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)


class InvalidParameterTest(unittest.TestCase):
    def test_invalid_constructor_arguments(self) -> None:
        bad_values = [0, -1, math.nan, math.inf, True, "1", None]
        for value in bad_values:
            for factory in (
                lambda v: TokenBucket(v, 1.0),
                lambda v: TokenBucket(1, v),
                lambda v: SlidingWindowCounter(v, 1.0),
                lambda v: SlidingWindowCounter(1, v),
            ):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    factory(value)

    def test_invalid_timestamps(self) -> None:
        for value in (math.nan, math.inf, "0", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(1, 1).allow(value)  # type: ignore[arg-type]

    def test_decreasing_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            limiter.allow(5.0)
            with self.subTest(limiter=limiter), self.assertRaises(ValueError):
                limiter.allow(4.0)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            for cost in (0, -1, 3):
                with self.subTest(limiter=limiter, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.allow(0.0, cost=cost)


if __name__ == "__main__":
    unittest.main()
