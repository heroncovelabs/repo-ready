import unittest

from repo_ready.rate_limit_sim_d25o1_068 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=2, capacity=5), [0.0] * 7)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True] * 5 + [False] * 2
        )
        self.assertEqual(
            [d.remaining for d in result.decisions], [4, 3, 2, 1, 0, 0, 0]
        )
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate=2, capacity=5, initial_tokens=0.5)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.25)
        self.assertTrue(bucket.request(1.25, cost=3).allowed)

    def test_retry_after_zero_when_allowed(self) -> None:
        decision = TokenBucket(rate=1, capacity=1).request(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_refill_precision_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1, initial_tokens=0)
        for i in range(100):
            self.assertFalse(bucket.request(i / 10).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10, capacity=3)
        bucket.request(0.0, cost=3)
        self.assertEqual(bucket.request(100.0).remaining, 2)

    def test_denied_requests_do_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2, initial_tokens=1)
        self.assertFalse(bucket.request(0.0, cost=2).allowed)
        self.assertTrue(bucket.request(0.0, cost=1).allowed)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"rate": 0, "capacity": 1},
            {"rate": -1, "capacity": 1},
            {"rate": 1, "capacity": 0},
            {"rate": float("nan"), "capacity": 1},
            {"rate": 1, "capacity": float("inf")},
            {"rate": True, "capacity": 1},
            {"rate": "1", "capacity": 1},
            {"rate": 1, "capacity": 2, "initial_tokens": 3},
            {"rate": 1, "capacity": 2, "initial_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        for cost in (0, -1, 3, float("nan")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=10), [0.0] * 12)
        self.assertEqual(result.allowed, 10)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.decisions[9].remaining, 0)
        self.assertAlmostEqual(result.max_retry_after_s, 11.0)

    def test_retry_after_crosses_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [0.0] * 10)
        denied = limiter.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(10.5).allowed)
        self.assertTrue(limiter.request(11.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10)
        simulate(limiter, [0.0] * 10)
        result = simulate(limiter, [15.0] * 6)
        self.assertEqual(result.allowed, 5)
        denied = result.decisions[-1]
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        self.assertTrue(limiter.request(16.0).allowed)

    def test_previous_window_weight_decays(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1)
        simulate(limiter, [0.0] * 4)
        decision = limiter.request(1.75)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_idle_gap_resets_counts(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1)
        simulate(limiter, [0.0, 0.0])
        self.assertEqual(limiter.request(5.0).remaining, 1)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1), (1, 0), (-1, 1), (1, float("inf"))):
            with self.subTest(limit=limit, window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=window_s)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).request(0.0, cost=3)


class TestSimulate(unittest.TestCase):
    def test_weighted_trace_entries(self) -> None:
        result = simulate(TokenBucket(rate=1, capacity=3), [(0.0, 2), (0.0, 2), 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual([d.cost for d in result.decisions], [2, 2, 1])

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1, capacity=1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_fails_closed_without_side_effects(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_malformed_trace_entries(self) -> None:
        for trace in ([(0.0,)], [(0.0, 1, 2)], [(0.0, 0)], ["soon"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1, capacity=1), trace)

    def test_deterministic_replay(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.5, 1.5, 1.5, 3.0]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
