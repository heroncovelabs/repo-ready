import math
import unittest

from repo_ready.rate_limit_sim_d24e1_330 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1)
        self.assertTrue(bucket.allow(0.0).allowed)
        steps = [i * 0.1 for i in range(1, 100)]
        decisions = [bucket.allow(t) for t in steps]
        self.assertFalse(any(d.allowed for d in decisions))
        self.assertAlmostEqual(decisions[-1].remaining, 0.99, places=9)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.allow(0.0, cost=3)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_missing_tokens(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.allow(0.0, cost=2)
        denied = bucket.allow(0.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).allow(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[2].remaining, 0.0)
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=12.5 the previous window still counts 75%: 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 * (10 - e) / 10 + 1 <= 4 once e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.allow(4.0)
        limiter.allow(4.0)
        denied = limiter.allow(4.0)
        # Wait 6s to the next window, then 2 * (10 - e) / 10 + 1 <= 2 at e = 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(4.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.allow(0.0).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1), [0.0, 0.0, 0.0, 0.5, 3.0])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.2, 0.9, 1.7, 1.7, 1.7]
        first = simulate(SlidingWindowCounter(2, 1), trace)
        second = simulate(SlidingWindowCounter(2, 1), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.allow(0.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "5", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=bad, refill_rate_per_s=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate_per_s=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_backwards_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.allow(5.0)
                with self.assertRaises(ValueError):
                    limiter.allow(4.0)

    def test_invalid_timestamps_and_costs(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (math.nan, math.inf, "1"):
                    with self.assertRaises(ValueError):
                        limiter.allow(bad)
                for bad_cost in (0, -1, 3):
                    with self.assertRaises(ValueError):
                        limiter.allow(0.0, cost=bad_cost)


if __name__ == "__main__":
    unittest.main()
