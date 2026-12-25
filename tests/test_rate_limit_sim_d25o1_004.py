import math
import unittest

from repo_ready.rate_limit_sim_d25o1_004 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        trace = [i / 10 for i in range(1, 100)] + [10.0]
        result = simulate(bucket, trace)
        self.assertEqual([d.allowed for d in result.decisions], [False] * 99 + [True])
        self.assertAlmostEqual(result.decisions[-1].remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3.0)
        simulate(bucket, [0.0, 0.0, 0.0])
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        simulate(bucket, [0.0, 0.0])
        denied = bucket.request(0.25, cost=2.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertTrue(bucket.request(0.25 + denied.retry_after_s, cost=2.0).allowed)

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(0.0)
        bucket.request(0.5)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_aggregate_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=4.0, capacity=1.0), [0.0, 0.0, (0.0, 1.0)])
        self.assertAlmostEqual(result.max_retry_after_s, 0.25)
        self.assertEqual(simulate(TokenBucket(1.0, 1.0), []).rejection_rate, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        # At 15s the previous window still weighs 4 * 0.5 = 2.
        decisions = simulate(limiter, [15.0, 15.0, 15.0]).decisions
        self.assertEqual([d.allowed for d in decisions], [True, True, False])

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [0.0] * 4)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Allowed once 4 * (1 - e / 10) + 1 <= 4, i.e. e = 2.5s.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        simulate(limiter, [4.0, 4.0])
        denied = limiter.request(6.0)
        self.assertAlmostEqual(denied.retry_after_s, 4.0 + 5.0)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1.0)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1.0, math.inf, math.nan, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_costs_and_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for ts, cost in ((0.0, 0.0), (0.0, -1.0), (0.0, 3.0), (math.nan, 1.0), (math.inf, 1.0)):
            with self.subTest(ts=ts, cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(ts, cost)

    def test_non_monotonic_trace_rejected_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 0.0, 1.0, 0.5])
        self.assertEqual(bucket.request(0.0).remaining, 1.0)

    def test_timestamp_before_limiter_history_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            limiter.request(4.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [5.0, 4.9])
        with self.assertRaises(ValueError):
            simulate(limiter, [(5.0, 1.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
