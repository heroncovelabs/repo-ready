import math
import unittest

from repo_ready.rate_limit_sim_d24e1_154 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1.0), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 8)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=10.0)
        bucket.request(0.0)
        bucket.request(0.0)
        # 0.3 s at 10 tokens/s refills exactly 3 tokens, capped at capacity 2.
        self.assertAlmostEqual(bucket.request(0.3).remaining, 1.0)
        # Ten 0.01 s steps accumulate float error but still refill one token.
        bucket.request(0.3)
        decisions = [bucket.request(0.3 + 0.01 * i) for i in range(1, 11)]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])

    def test_refill_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=1.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=4.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_requests_report_zero_retry_after(self) -> None:
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.0), [0.0, 0.5])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0.0, 0.0])
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [
            (0, 1.0),
            (-1, 1.0),
            (0.5, 1.0),
            (math.inf, 1.0),
            (5, 0),
            (5, -2.0),
            (5, math.nan),
            (True, 1.0),
            ("5", 1.0),
        ]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=capacity, refill_rate_per_s=rate)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        # At t=12.5, 75% of the previous window overlaps: estimate 3.0.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(9.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Estimate must fall to 3: 4 * (1 - x / 10) <= 3 -> x = 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(2.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        # Wait 6 s to the next window, then 2 * (1 - x / 10) <= 1 -> x = 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-3, 1.0),
            (2.5, 1.0),
            (True, 1.0),
            (3, 0),
            (3, -1.0),
            (3, math.inf),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestSimulateTraceValidation(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(capacity=1, refill_rate_per_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        # Validation happens up front, so no tokens were consumed.
        self.assertTrue(bucket.request(0.0).allowed)

    def test_invalid_timestamps_rejected(self) -> None:
        for bad in [math.nan, math.inf, "1.0", None, True]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, bad])

    def test_direct_requests_reject_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(2, 1.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.request(5.0)
                with self.assertRaises(ValueError):
                    limiter.request(4.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.2, 0.2, 0.9, 1.5, 1.5, 1.5, 3.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
