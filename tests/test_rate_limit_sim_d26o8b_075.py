import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_075 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)
        self.assertEqual(result.stats.max_consecutive_rejections, 2)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        # 0.1 * 0.1 accumulated ten times must not drift below one token.
        for step in range(1, 10):
            self.assertFalse(bucket.request(step * 1.0).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1.0).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 the previous window still contributes 4 * 0.5 = 2.
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 10.0, 10.0):
            self.assertTrue(limiter.request(t).allowed)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Need 2 * (1 - e / 10) + 2 + 1 <= 4, so e >= 5 -> wait 4s.
        self.assertAlmostEqual(denied.retry_after_s, 4.0)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(0.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * (1 - e / 10) + 1 <= 2 -> e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_adjacent_window_detected_with_fractional_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=0.1)
        limiter.request(0.2)
        limiter.request(0.2)
        # The previous window still weighs about 2 * 0.8 = 1.6 at t=0.32.
        self.assertFalse(limiter.request(0.32).allowed)

    def test_gap_longer_than_window_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        decision = limiter.request(5.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.3, 0.7, 2.0, 2.0, 2.1]
        first = simulate(TokenBucket(2.0, 3.0), trace)
        second = simulate(TokenBucket(2.0, 3.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed_without_mutation(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1.0, window_s=bad)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2.0, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=0.0)
                with self.assertRaises(ValueError):
                    limiter.request(0.0, cost=3.0)

    def test_backwards_timestamp_on_limiter(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2.0, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.9)

    def test_non_finite_timestamp(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1.0), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
