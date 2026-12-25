import math
import unittest

from repo_ready.rate_limit_sim_d25o2_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5), [0.0] * 7)

        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual(
            [d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0]
        )
        self.assertEqual((result.total, result.allowed, result.denied), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)

        denied = bucket.acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.acquire(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.acquire(0.0).allowed)

        early = bucket.acquire(9.999)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.retry_after_s, 0.001)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_accumulates_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1)
        trace = [0.0] + [round(0.01 * i, 2) for i in range(1, 11)]
        result = simulate(bucket, trace)

        self.assertEqual([d.allowed for d in result.decisions].count(True), 2)
        self.assertTrue(result.decisions[-1].allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        simulate(bucket, [0.0, 0.0, 0.0])

        result = simulate(bucket, [1000.0] * 4)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.denied, 1)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in [
            (0, 5),
            (-1.0, 5),
            (math.nan, 5),
            (math.inf, 5),
            (True, 5),
            ("1", 5),
            (1.0, 0),
            (1.0, -3),
            (1.0, 0.5),
        ]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=rate, capacity=capacity)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        result = simulate(limiter, [0, 1, 2, 3, 4])

        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 4 + [False]
        )
        self.assertEqual(
            [d.remaining for d in result.decisions], [3.0, 2.0, 1.0, 0.0, 0.0]
        )

    def test_retry_after_waits_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        result = simulate(limiter, [0, 1, 2, 3, 4])

        retry = result.decisions[-1].retry_after_s
        self.assertAlmostEqual(retry, 8.5)
        self.assertTrue(limiter.acquire(4 + retry).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        simulate(limiter, [5, 6, 7, 8])

        denied = limiter.acquire(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.8)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(limiter.acquire(12.5).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        simulate(limiter, [0.5] * 10)

        result = simulate(limiter, [1.5] * 10)
        self.assertEqual(result.allowed, 5)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0, 0.0])

        result = simulate(limiter, [5.0, 5.0])
        self.assertEqual(result.denied, 0)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window in [
            (0, 1.0),
            (-2, 1.0),
            (0.5, 1.0),
            (5, 0),
            (5, -1.0),
            (5, math.inf),
        ]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.25, 1.0, 1.0, 3.7]
        first = simulate(SlidingWindowCounter(3, 1.0), trace)
        second = simulate(SlidingWindowCounter(3, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [0.0, 1.0, 0.5])
                # Validation happens up front, so no request was consumed.
                self.assertIsNone(limiter.last_timestamp)

    def test_trace_before_previous_call_rejected(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.acquire(5.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [4.0])
        with self.assertRaises(ValueError):
            bucket.acquire(4.9)

    def test_non_finite_or_non_numeric_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0", None, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 1), [0.0, bad])


if __name__ == "__main__":
    unittest.main()
