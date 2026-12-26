import unittest

from repo_ready.rate_limit_sim_d26o7c_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertEqual(result.max_consecutive_rejections, 2)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1, initial_tokens=0)
        self.assertFalse(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.05).allowed)
        decision = bucket.allow(0.1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_retry_after_is_honoured(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate_per_s": 0, "capacity": 1},
            {"rate_per_s": -1, "capacity": 1},
            {"rate_per_s": 1, "capacity": 0},
            {"rate_per_s": float("nan"), "capacity": 1},
            {"rate_per_s": 1, "capacity": float("inf")},
            {"rate_per_s": True, "capacity": 1},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": 3},
            {"rate_per_s": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.allow(0.0, cost=3)

    def test_time_going_backwards_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=2)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.allow(ts).allowed)
        # At t=12.5 the previous window still weighs 4 * 0.75 = 3.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.allow(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for ts in (0.0, 1.0, 2.0, 3.0):
            limiter.allow(ts)
        limiter.allow(12.5)
        denied = limiter.allow(13.0)
        self.assertFalse(denied.allowed)
        # Needs 4 * (1 - f) + 1 + 1 <= 4, i.e. f >= 0.5 -> t = 15.0.
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.allow(13.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; needs 2 * (1 - f) + 1 <= 2 -> f >= 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.allow(14.9).allowed)
        self.assertTrue(limiter.allow(15.0).allowed)

    def test_counts_reset_after_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.allow(0.0).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1.0), (-2, 1.0), (1, 0.0), (1, float("nan")), ("3", 1.0)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)


class TestSimulateTrace(unittest.TestCase):
    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        # The limiter was not touched, so the first request still succeeds.
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_invalid_trace_values(self) -> None:
        for trace in ([0.0, float("nan")], [0.0, "1"], [True], "012"):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate_trace(TokenBucket(rate_per_s=1, capacity=1), trace)

    def test_empty_trace(self) -> None:
        result = simulate_trace(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.2, 0.4, 0.4, 1.5, 1.5, 1.5, 1.6]
        first = simulate_trace(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        second = simulate_trace(TokenBucket(rate_per_s=2.0, capacity=3), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
