import math
import unittest

from repo_ready.rate_limit_sim_d26o7c_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(capacity=10, refill_rate_per_s=0.1)
        for _ in range(10):
            bucket.acquire(0.0)
        decision = bucket.acquire(9.99)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.999)
        decision = bucket.acquire(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=3, refill_rate_per_s=2)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(100.0).remaining, 2.0)

    def test_retry_after_is_exact(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4)
        bucket.acquire(1.0, cost=2)
        denied = bucket.acquire(1.1, cost=2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.acquire(1.1 + denied.retry_after_s, cost=2).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).acquire(0.0).retry_after_s, 0.0)

    def test_weighted_trace(self) -> None:
        result = simulate(TokenBucket(4, 1), [(0.0, 3), (0.5, 2), (1.0, 2)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.max_retry_after_s, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False, False])
        self.assertEqual([d.remaining for d in result.decisions[:3]], [2.0, 1.0, 0.0])
        self.assertEqual(result.rejected, 2)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(5.0)
        # At t=15 the previous window weighs 0.5, so the estimate is 2.
        decision = limiter.acquire(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            limiter.acquire(5.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        # Need 4 * (1 - e / 10) + 1 <= 4, i.e. e >= 2.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.acquire(4.0)
        limiter.acquire(6.0)
        denied = limiter.acquire(8.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; need 2 * (1 - e / 10) + 1 <= 2, i.e. e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        limiter.acquire(0.0)
        decision = limiter.acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_or_non_finite_parameters(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=bad, refill_rate_per_s=1)
                with self.assertRaises(ValueError):
                    TokenBucket(capacity=1, refill_rate_per_s=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_cost(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                for bad in (0, -1, math.nan, 3):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=bad)

    def test_non_monotonic_timestamps(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.9)

    def test_invalid_trace_fails_closed_without_mutating_state(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bad_traces = (
            [0.0, 1.0, 0.5],
            [0.0, math.nan],
            [0.0, "1.0"],
            [(0.0, 1, 2)],
            [(0.0, 5)],
        )
        for trace in bad_traces:
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
        self.assertEqual(bucket.acquire(0.0).remaining, 1.0)

    def test_trace_before_limiter_clock_rejected(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1)
        bucket.acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [9.0, 11.0])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejection_rate, result.max_retry_after_s), (0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
