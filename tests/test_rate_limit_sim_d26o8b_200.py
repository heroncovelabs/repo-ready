import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_200 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.request(0.0, cost=2)
        decision = bucket.request(0.1, cost=0.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5, places=12)
        for step in range(1, 11):
            decision = bucket.request(0.1 + step * 0.01, cost=0.1)
            self.assertTrue(decision.allowed, step)
        self.assertAlmostEqual(decision.remaining, 0.5, places=9)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.request(100.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertFalse(bucket.request(0.1 + denied.retry_after_s - 0.01).allowed)

    def test_request_allowed_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 the previous window weighs 0.5: estimate 2 leaves room for 2.
        self.assertTrue(limiter.request(15.0).allowed)
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(0.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Previous count 4 must decay to 3: a quarter of the window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(4.0)
        limiter.request(4.0)
        denied = limiter.request(6.0)
        self.assertFalse(denied.allowed)
        # Wait 4s to the boundary, then half a window for the count of 2 to decay to 1.
        self.assertAlmostEqual(denied.retry_after_s, 9.0)
        self.assertFalse(limiter.request(6.0 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(limiter.request(6.0 + denied.retry_after_s).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertTrue(limiter.request(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_reported(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=1), [0.0, 0.0, 0.25])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)
        self.assertEqual([d.retry_after_s for d in result.decisions][0], 0.0)

    def test_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.5, 0.5, 2.0, 2.0, 2.0]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (0, -1, 3, math.nan):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=bad)
                self.assertIsNone(limiter.last_timestamp)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_timestamp_before_previous_request_rejected(self) -> None:
        limiter = SlidingWindowCounter(1, 1.0)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            limiter.request(4.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.5])

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, None):
            with self.assertRaises(ValueError):
                TokenBucket(1.0, 1.0).request(bad)


if __name__ == "__main__":
    unittest.main()
