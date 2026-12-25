import unittest

from repo_ready.rate_limit_sim_d25o1_056 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.check(0.0).allowed)
        # Ten 1s steps of 0.1 tokens must add up to a whole token.
        for step in range(1, 10):
            decision = bucket.check(float(step))
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, 0.1 * step)
        self.assertTrue(bucket.check(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.check(0.0)
        decision = bucket.check(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.check(0.0)
        bucket.check(0.0)
        denied = bucket.check(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.check(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        bucket.check(0.0, cost=5)
        denied = bucket.check(1.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.check(0.0, cost=3)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.check(5.0)
        with self.assertRaises(ValueError):
            bucket.check(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.check(0.0)
        # At t=15 half of the previous window overlaps: estimate = 4 * 0.5.
        first = counter.check(15.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        second = counter.check(15.0)
        self.assertTrue(second.allowed)
        self.assertAlmostEqual(second.remaining, 0.0)
        self.assertFalse(counter.check(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.check(0.0)
        denied = counter.check(10.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - e/10) + 1 <= 4, i.e. e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(counter.check(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.check(4.0)
        counter.check(4.0)
        denied = counter.check(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts in 4s; then 2 * (1 - e/10) + 1 <= 2 needs e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(counter.check(14.9).allowed)
        self.assertTrue(counter.check(15.0).allowed)

    def test_long_gap_resets_counts(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.check(0.0)
        decision = counter.check(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in [(0, 1.0), (-3, 1.0), (3, 0.0), (3, -1.0), (3, float("nan")), (None, 1.0)]:
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.check(2.0)
        with self.assertRaises(ValueError):
            counter.check(1.0)


class TestSimulate(unittest.TestCase):
    def test_non_monotonic_trace_fails_before_any_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # The limiter is untouched, so its full burst is still available.
        self.assertTrue(bucket.check(0.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, float("inf")])

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_aggregate_stats_for_bursty_trace(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=3), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, True, True, False])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)


if __name__ == "__main__":
    unittest.main()
