import unittest

from repo_ready.rate_limit_sim_d27o9b_148 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTestCase(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_steps(self) -> None:
        # 0.1 s steps at 10 tokens/s refill exactly one token despite float error.
        trace = [0.0]
        for _ in range(29):
            trace.append(trace[-1] + 0.1)
        result = simulate(TokenBucket(rate_per_s=10.0, capacity=1), trace)
        self.assertTrue(all(d.allowed for d in result.decisions))
        self.assertEqual(result.rejected, 0)

    def test_partial_refill_and_capacity_cap(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        for _ in range(3):
            bucket.acquire(0.0)
        decision = bucket.acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        # A long idle period refills only up to capacity.
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1.0, 1), (1.0, 0), (1.0, -2), (1.0, 0.5),
                               (float("nan"), 1), (float("inf"), 1), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_out_of_order_timestamp_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)
        self.assertAlmostEqual(bucket.acquire(5.0).remaining, 0.0)


class SlidingWindowCounterTestCase(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (1.0, 2.0, 3.0, 4.0):
            self.assertTrue(limiter.acquire(ts).allowed)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.acquire(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.acquire(12.6).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (1.0, 2.0, 3.0, 4.0):
            limiter.acquire(ts)
        limiter.acquire(12.5)
        denied = limiter.acquire(13.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - f) + 1 + 1 <= 4  ->  f >= 0.5  ->  t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_when_current_window_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(0.0)
        limiter.acquire(1.0)
        denied = limiter.acquire(2.0)
        self.assertFalse(denied.allowed)
        # Next window at t=10; need 2 * (1 - f) + 1 <= 2  ->  f >= 0.5  ->  t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 13.0)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.acquire(0.0).allowed)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0),
                              (1, 0), (1, -1.0), (1, float("nan"))]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class SimulateTestCase(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens before any request is applied.
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(1, 1.0), [0.0, bad])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.allowed, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
