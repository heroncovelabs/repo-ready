import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=0.1)
        for _ in range(3):
            self.assertTrue(bucket.request(0.0).allowed)
        # Ten steps of 1s at 0.1 tokens/s accumulate one token despite float drift.
        for step in range(1, 10):
            decision = bucket.request(float(step))
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, step * 0.1)
        self.assertTrue(bucket.request(10.0).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).request(0.0).retry_after_s, 0.0)

    def test_sustained_rate(self) -> None:
        trace = [i * 0.25 for i in range(41)]  # 4 req/s for 10s
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=2), trace)
        # Initial burst of 2 plus 2 tokens/s over 10s.
        self.assertEqual(result.allowed, 22)
        self.assertAlmostEqual(result.max_retry_after_s, 0.25)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(2, 1)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still overlaps 75%: 4 * 0.75 = 3 used.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.request(5.0)
        limiter.request(12.5)
        denied = limiter.request(12.5)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e/10) + 1 <= 3 -> e = 5, i.e. t = 15.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(12.5 + denied.retry_after_s).allowed)

    def test_retry_after_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(4.0)
        # Next window starts at 10; need 2 * (1 - e/10) + 1 <= 2 -> e = 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.request(0.0)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (-3, 1), (1, 0), (1, -0.5), (math.nan, 1), ("5", 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestTraceValidation(unittest.TestCase):
    def test_decreasing_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_must_continue_after_last_request(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1)
        limiter.request(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0])

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1, 1), [0.0, bad])

    def test_direct_request_rejects_time_travel(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
