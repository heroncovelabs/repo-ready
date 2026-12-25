import unittest

from repo_ready.rate_limit_sim_d25o2_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.denied), (8, 5, 3))
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        # Ten 1-second steps refill exactly one token despite 0.1 rounding.
        for step in range(1, 10):
            self.assertFalse(bucket.allow(float(step)).allowed)
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0, cost=3)
        decision = bucket.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0, cost=2)
        denied = bucket.allow(0.25, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 1.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.allow(0.25 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_requests_have_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).allow(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.denied, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        # At t=15 half of the previous window overlaps: estimate 2.
        decision = limiter.allow(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.allow(5.0)
        denied = limiter.allow(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.allow(12.4).allowed)
        self.assertTrue(limiter.allow(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(4.0)
        # Next window opens at 10; then 2 * (1 - e/10) + 1 <= 2 needs e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(0.0)
        self.assertTrue(limiter.allow(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=0.5, capacity=1), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.max_retry_after_s, 2.0)

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.allow(0.0).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_decreasing_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.allow(5.0)
                with self.assertRaises(ValueError):
                    limiter.allow(4.0)

    def test_invalid_timestamp_and_cost_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for bad in (-1.0, float("nan"), None):
            with self.subTest(timestamp=bad):
                with self.assertRaises(ValueError):
                    bucket.allow(bad)
        for bad in (0, -1, 3):
            with self.subTest(cost=bad):
                with self.assertRaises(ValueError):
                    bucket.allow(0.0, cost=bad)


if __name__ == "__main__":
    unittest.main()
