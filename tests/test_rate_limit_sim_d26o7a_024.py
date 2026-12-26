import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)

        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual(
            [d.remaining for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5, initial_tokens=0.5)

        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.allow(0.25).allowed)

        heavy = bucket.allow(0.25, cost=3.0)
        self.assertFalse(heavy.allowed)
        self.assertAlmostEqual(heavy.retry_after_s, 1.5)
        self.assertTrue(bucket.allow(1.75, cost=3.0).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)

        first = bucket.allow(0.0)
        self.assertFalse(first.allowed)
        self.assertAlmostEqual(first.retry_after_s, 10.0)

        partial = bucket.allow(3.0)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.remaining, 0.3)
        self.assertAlmostEqual(partial.retry_after_s, 7.0)

        # 0.3 + 0.7 accumulates float error; the refilled token must still count.
        refilled = bucket.allow(10.0)
        self.assertTrue(refilled.allowed)
        self.assertAlmostEqual(refilled.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        simulate(bucket, [0.0, 0.0, 0.0])

        result = simulate(bucket, [1000.0] * 4)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 3 + [False])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_steady_trace_at_refill_rate_is_never_rejected(self) -> None:
        trace = [i * 0.5 for i in range(20)]
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), trace)
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(
            SlidingWindowCounter(limit=10, window_s=60.0), [float(i) for i in range(11)]
        )

        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.decisions[9].remaining, 0.0)
        self.assertEqual(result.decisions[0].remaining, 9.0)

    def test_retry_after_when_current_window_is_full(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        simulate(limiter, [float(i) for i in range(10)])

        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 60; previous weight must drop to 0.9 (6 s in).
        self.assertAlmostEqual(denied.retry_after_s, 56.0)
        self.assertFalse(limiter.allow(65.9).allowed)
        self.assertTrue(limiter.allow(66.0).allowed)

    def test_retry_after_while_previous_window_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60.0)
        simulate(limiter, [50.0] * 10)

        burst = simulate(limiter, [90.0] * 6)
        self.assertEqual([d.allowed for d in burst.decisions], [True] * 5 + [False])
        denied = burst.decisions[-1]
        self.assertAlmostEqual(denied.remaining, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 6.0)
        self.assertTrue(limiter.allow(96.0).allowed)

    def test_idle_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])

        result = simulate(limiter, [5.0, 5.0, 5.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])


class TestValidation(unittest.TestCase):
    BAD_POSITIVES = (0, -1, -0.5, math.nan, math.inf, True, "1", None)

    def test_token_bucket_rejects_invalid_parameters(self) -> None:
        for bad in self.BAD_POSITIVES:
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1)
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1, capacity=bad)
        for bad in (-0.1, 1.5, math.nan, True):
            with self.subTest(initial_tokens=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1, capacity=1, initial_tokens=bad)

    def test_sliding_window_rejects_invalid_parameters(self) -> None:
        for bad in self.BAD_POSITIVES:
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_costs_raise(self) -> None:
        for limiter in (TokenBucket(1, 2), SlidingWindowCounter(2, 1.0)):
            for bad in (0, -1, math.nan, 3):
                with self.subTest(limiter=type(limiter).__name__, cost=bad):
                    with self.assertRaises(ValueError):
                        limiter.allow(0.0, cost=bad)

    def test_backwards_timestamp_raises(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1.0)):
            limiter.allow(5.0)
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.allow(4.999)

    def test_non_monotonic_trace_fails_closed_without_consuming(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # No request from the rejected trace was applied.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_timestamps_raise(self) -> None:
        for bad in (math.nan, math.inf, "0"):
            with self.subTest(timestamp=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_empty_trace_yields_zero_stats(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)


if __name__ == "__main__":
    unittest.main()
