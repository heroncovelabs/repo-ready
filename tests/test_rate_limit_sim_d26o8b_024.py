import math
import unittest

from repo_ready.rate_limit_sim_d26o8b_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(capacity=5, refill_rate_per_s=1.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=0.1)
        self.assertTrue(bucket.acquire(0.0).allowed)
        denied = bucket.acquire(9.999)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.9999)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_accumulates_over_many_small_steps(self) -> None:
        bucket = TokenBucket(capacity=1, refill_rate_per_s=3.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        times = [i / 30 for i in range(1, 10)]
        self.assertTrue(all(not bucket.acquire(t).allowed for t in times))
        self.assertTrue(bucket.acquire(1 / 3).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=1.0)
        bucket.acquire(0.0)
        decision = bucket.acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(capacity=2, refill_rate_per_s=4.0)
        bucket.acquire(0.0)
        bucket.acquire(0.0)
        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1, 1).acquire(0.0).retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for capacity, rate in [
            (0, 1),
            (-1, 1),
            (0.5, 1),
            (1, 0),
            (1, -2.0),
            (math.inf, 1),
            (1, math.nan),
            (True, 1),
            ("5", 1),
        ]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(capacity, rate)

    def test_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(1, 1)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.acquire(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.acquire(1.0).allowed)
        # At t=15 the previous window weighs 0.5: estimate 2, room for 2 more.
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertTrue(limiter.acquire(15.0).allowed)
        self.assertFalse(limiter.acquire(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.acquire(1.0)
        limiter.acquire(15.0)
        limiter.acquire(15.0)
        denied = limiter.acquire(15.0)
        # Needs 4 * (1 - e/10) + 2 + 1 <= 4, i.e. e >= 7.5.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.acquire(15.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.acquire(2.0)
        limiter.acquire(2.0)
        denied = limiter.acquire(4.0)
        # Wait 6s to the boundary, then 2 * (1 - e/10) + 1 <= 2 needs e >= 5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.acquire(14.9).allowed)
        self.assertTrue(limiter.acquire(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.acquire(0.0).allowed)
        self.assertTrue(limiter.acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1.0), (-3, 1.0), (1.5, 1.0), (True, 1.0), (1, 0), (1, -1.0), (1, math.inf)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 3.0]
        result = simulate(TokenBucket(capacity=2, refill_rate_per_s=1.0), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True, False, False, True],
        )
        self.assertEqual((result.allowed, result.rejected), (4, 4))
        self.assertAlmostEqual(result.rejection_rate, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_invalid_trace_fails_closed_without_consuming_quota(self) -> None:
        for trace in ([1.0, 0.5], [0.0, math.nan], [math.inf], ["1"], [None]):
            bucket = TokenBucket(capacity=1, refill_rate_per_s=1.0)
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
                self.assertTrue(bucket.acquire(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
