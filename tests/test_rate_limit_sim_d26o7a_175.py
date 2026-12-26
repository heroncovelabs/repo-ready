import unittest

from repo_ready.rate_limit_sim_d26o7a_175 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_at_exact_intervals(self) -> None:
        trace = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        result = simulate(TokenBucket(rate_per_s=10.0, capacity=1.0), trace)
        self.assertEqual(result.rejected, 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)

    def test_cost_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4.0, cost=3.0)
        self.assertEqual(bucket.request(0.0), Decision(0.0, True, 0.0, 1.0))
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [0.0, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighting(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        simulate(limiter, [5.0] * 10)
        result = simulate(limiter, [12.0, 12.0, 12.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 1.0)
        self.assertTrue(limiter.request(13.0).allowed)

    def test_retry_after_spanning_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=10.0)
        simulate(limiter, [0.0, 0.0, 0.0])
        denied = limiter.request(1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.0 + 10.0 / 3 - 1.0)
        self.assertFalse(limiter.request(1.0 + denied.retry_after_s - 0.01).allowed)
        self.assertTrue(limiter.request(1.0 + denied.retry_after_s).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0), Decision(5.0, True, 0.0, 1.0))


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_non_monotonic_trace_rejected_without_mutation(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertEqual(bucket.request(0.0).remaining, 1.0)

    def test_trace_earlier_than_limiter_state_rejected(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.request(10.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [9.0])

    def test_invalid_trace_values(self) -> None:
        for trace in ([float("nan")], [float("inf")], ["1.0"], [True], "abc", None):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1.0), trace)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_parameters(self) -> None:
        bad = [
            {"rate_per_s": 0.0, "capacity": 1.0},
            {"rate_per_s": -1.0, "capacity": 1.0},
            {"rate_per_s": float("inf"), "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": 0.0},
            {"rate_per_s": 1.0, "capacity": float("nan")},
            {"rate_per_s": True, "capacity": 1.0},
            {"rate_per_s": 1.0, "capacity": 1.0, "cost": 0.0},
            {"rate_per_s": 1.0, "capacity": 1.0, "cost": 2.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_sliding_window_parameters(self) -> None:
        bad = [
            {"limit": 0, "window_s": 1.0},
            {"limit": -3, "window_s": 1.0},
            {"limit": 3, "window_s": 0.0},
            {"limit": 3, "window_s": "1"},
            {"limit": 3, "window_s": 1.0, "cost": 4.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlidingWindowCounter(**kwargs)

    def test_backwards_timestamp_on_request(self) -> None:
        for limiter in (TokenBucket(1.0, 1.0), SlidingWindowCounter(1, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(4.999)


if __name__ == "__main__":
    unittest.main()
