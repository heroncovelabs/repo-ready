import math
import unittest

from repo_ready.rate_limit_sim_m23_a06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4, 3, 2, 1, 0])

    def test_partial_refill_reports_fractional_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2, capacity=4)
        for _ in range(4):
            bucket.request(0.0)
        decision = bucket.request(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10, capacity=1)
        trace = [i * 0.1 for i in range(1000)]
        result = simulate(bucket, trace)
        self.assertEqual(result.rejected, 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=100, capacity=3)
        bucket.request(0.0)
        result = simulate(bucket, [1000.0] * 4)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.decisions[0].remaining, 2)

    def test_retry_after_is_exact_wait_for_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertFalse(bucket.request(1.9).allowed)
        self.assertTrue(bucket.request(0.5 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [
            (0, 1),
            (-1, 1),
            (math.nan, 1),
            (math.inf, 1),
            ("1", 1),
            (True, 1),
            (1, 0),
            (1, -2),
            (1, 0.5),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_timestamp_moving_backwards_raises(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_non_finite_timestamp_raises(self) -> None:
        for bad in (math.nan, math.inf, "0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(1, 1).request(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_is_capped_at_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=4, window_s=10), [0.0] * 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual([d.remaining for d in result.decisions[:4]], [3, 2, 1, 0])

    def test_retry_after_crosses_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(0.0)
        denied = limiter.request(0.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; previous weight 4 * (1 - e/10) <= 3 at e=2.5.
        self.assertAlmostEqual(denied.retry_after_s, 12.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.8)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1)
        simulate(limiter, [0.5] * 10)
        decision = limiter.request(1.75)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 10 - 2.5 - 1)

    def test_counts_expire_after_two_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        result = simulate(limiter, [2.0, 2.0, 2.0])
        self.assertEqual(result.allowed, 2)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [
            (0, 1),
            (-1, 1),
            (1.5, 1),
            (True, 1),
            (1, 0),
            (1, -1),
            (1, math.nan),
            (1, math.inf),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)

    def test_timestamp_moving_backwards_raises(self) -> None:
        limiter = SlidingWindowCounter(1, 1)
        limiter.request(1.0)
        with self.assertRaises(ValueError):
            limiter.request(0.5)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1, capacity=2), [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        self.assertEqual(result.decisions[3].timestamp, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 1.3, 1.3, 1.31, 2.9]
        first = simulate(SlidingWindowCounter(3, 1), trace)
        second = simulate(SlidingWindowCounter(3, 1), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed_without_touching_limiter(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        decision = bucket.request(0.0)
        self.assertTrue(decision.allowed)

    def test_non_finite_trace_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1), [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
