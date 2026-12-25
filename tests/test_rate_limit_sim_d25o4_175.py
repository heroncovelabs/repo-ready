import math
import unittest

from repo_ready.rate_limit_sim_d25o4_175 import (
    Decision,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=2, capacity=5)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual(decisions[5].remaining, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=3, capacity=10)
        self.assertTrue(bucket.request(0.0, cost=10).allowed)
        self.assertEqual(bucket.tokens, 0.0)
        # 1/3 s at 3 tokens/s refills exactly one token.
        decision = bucket.request(1 / 3, cost=1)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10, capacity=4)
        bucket.request(0.0, cost=4)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 3.0)

    def test_retry_after_is_time_until_enough_tokens(self) -> None:
        bucket = TokenBucket(rate=4, capacity=2)
        bucket.request(0.0, cost=2)
        decision = bucket.request(0.1, cost=1)
        self.assertFalse(decision.allowed)
        # 0.4 tokens refilled, 0.6 missing, at 4 tokens/s -> 0.15 s.
        self.assertAlmostEqual(decision.retry_after_s, 0.15)
        self.assertAlmostEqual(decision.remaining, 0.4)
        self.assertTrue(bucket.request(0.25, cost=1).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.5).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_cost_above_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=2).request(0.0, cost=3)

    def test_decision_fields(self) -> None:
        decision = TokenBucket(rate=1, capacity=3).request(2.0, cost=2)
        self.assertEqual(decision, Decision(2.0, 2.0, True, 0.0, 1.0))

    def test_invalid_parameters_raise(self) -> None:
        for rate, capacity in ((0, 1), (-1, 1), (math.nan, 1), (math.inf, 1), (True, 1), ("2", 1), (1, 0), (1, -2)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_request_inputs_raise(self) -> None:
        bucket = TokenBucket(rate=1, capacity=5)
        for timestamp, cost in ((-1.0, 1.0), (math.nan, 1.0), (0.0, 0.0), (0.0, -1.0)):
            with self.subTest(timestamp=timestamp, cost=cost), self.assertRaises(ValueError):
                bucket.request(timestamp, cost=cost)

    def test_non_monotonic_timestamps_raise(self) -> None:
        bucket = TokenBucket(rate=1, capacity=5)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10)
        decisions = [window.request(float(t)) for t in (0, 1, 2, 3)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_retry_after_until_oldest_leaves_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10)
        for t in (0.0, 1.0, 2.0):
            window.request(t)
        decision = window.request(3.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 7.0)

    def test_window_boundary_evicts_exactly_at_window_length(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10)
        for t in (0.0, 1.0, 2.0):
            window.request(t)
        # At t=10 the request from t=0 is exactly window_s old and no longer counts.
        self.assertTrue(window.request(10.0).allowed)
        denied = window.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_denied_request_is_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_cost_other_than_one_raises(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).request(0.0, cost=2)

    def test_invalid_parameters_raise(self) -> None:
        for limit, window_s in ((0, 1), (-1, 1), (1.5, 1), (True, 1), (2, 0), (2, -1), (2, math.nan)):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)

    def test_non_monotonic_and_negative_timestamps_raise(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1)
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2, window_s=1).request(-0.5)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        trace = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1.0, 1.0)]
        decisions, stats = simulate(bucket, trace)
        self.assertEqual([d.allowed for d in decisions], [True, True, False, True])
        self.assertAlmostEqual(decisions[2].retry_after_s, 1.0)
        self.assertEqual(
            stats,
            SimulationStats(
                total=4,
                allowed=3,
                denied=1,
                rejection_rate=0.25,
                max_retry_after_s=1.0,
            ),
        )

    def test_empty_trace(self) -> None:
        decisions, stats = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual(decisions, [])
        self.assertEqual(stats, SimulationStats(0, 0, 0, 0.0, 0.0))

    def test_all_allowed_has_zero_rejection(self) -> None:
        _, stats = simulate(SlidingWindowCounter(limit=5, window_s=1), [(0.0, 1.0), (0.5, 1.0)])
        self.assertEqual((stats.allowed, stats.denied, stats.rejection_rate), (2, 0, 0.0))

    def test_malformed_trace_raises(self) -> None:
        for trace in ([(0.0,)], ["ab"], [(0.0, 1.0, 2.0)], [(-1.0, 1.0)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1, capacity=1), trace)

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1, capacity=1), [(2.0, 1.0), (1.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
