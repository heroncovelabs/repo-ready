import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o6b_024 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.offer(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_consumes_nothing(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=1.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        denied = bucket.offer(1.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        allowed = bucket.offer(2.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.offer(0.0)
        decision = bucket.offer(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4.0, initial=0.0)
        denied = bucket.offer(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)
        allowed = bucket.offer(0.5)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)

    def test_retry_after_for_larger_cost(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=5.0, initial=1.0)
        decision = bucket.offer(0.0, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.5)

    def test_allowed_at_exact_retry_time(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=5.0, initial=1.0)
        self.assertEqual(bucket.offer(0.0, cost=3.0).retry_after_s, 0.5)
        self.assertTrue(bucket.offer(0.5, cost=3.0).allowed)

    def test_initial_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0, initial=2.0)
        self.assertEqual(bucket.tokens, 2.0)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertTrue(bucket.offer(0.0).allowed)
        self.assertFalse(bucket.offer(0.0).allowed)

    def test_decision_is_frozen(self) -> None:
        decision = TokenBucket(rate=1.0, capacity=1.0).offer(0.0)
        self.assertIsInstance(decision, Decision)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]

    def test_invalid_parameters_raise(self) -> None:
        bad_cases = [
            {"rate": 0.0, "capacity": 1.0},
            {"rate": -1.0, "capacity": 1.0},
            {"rate": float("nan"), "capacity": 1.0},
            {"rate": float("inf"), "capacity": 1.0},
            {"rate": "1", "capacity": 1.0},
            {"rate": True, "capacity": 1.0},
            {"rate": 1.0, "capacity": 0.0},
            {"rate": 1.0, "capacity": -2.0},
            {"rate": 1.0, "capacity": float("nan")},
            {"rate": 1.0, "capacity": 1.0, "initial": -0.5},
            {"rate": 1.0, "capacity": 1.0, "initial": 1.5},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucket(**kwargs)

    def test_invalid_cost_raises(self) -> None:
        for cost in (0.0, -1.0, 2.0, float("nan")):
            bucket = TokenBucket(rate=1.0, capacity=1.0)
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.offer(0.0, cost=cost)

    def test_non_monotonic_timestamp_raises_and_keeps_state(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.offer(5.0)
        with self.assertRaises(ValueError):
            bucket.offer(4.0)
        self.assertEqual(bucket.tokens, 1.0)
        self.assertTrue(bucket.offer(5.0).allowed)

    def test_non_finite_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for ts in (float("nan"), float("inf"), "0", None):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.offer(ts)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.offer(0.0)
        second = counter.offer(1.0)
        third = counter.offer(2.0)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 1.0)
        self.assertTrue(second.allowed)
        self.assertEqual(second.remaining, 0.0)
        self.assertFalse(third.allowed)
        self.assertEqual(third.remaining, 0.0)

    def test_retry_after_is_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.offer(0.0)
        counter.offer(1.0)
        denied = counter.offer(2.0)
        self.assertEqual(denied.retry_after_s, 8.0)

    def test_window_slides_and_frees_slot(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.offer(0.0)
        counter.offer(1.0)
        self.assertFalse(counter.offer(9.0).allowed)
        self.assertEqual(counter.offer(9.0).retry_after_s, 1.0)
        allowed = counter.offer(10.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)
        self.assertFalse(counter.offer(10.5).allowed)

    def test_invalid_parameters_raise(self) -> None:
        bad_cases = [
            (0, 1.0),
            (-1, 1.0),
            (1.5, 1.0),
            (True, 1.0),
            ("2", 1.0),
            (2, 0.0),
            (2, -1.0),
            (2, float("nan")),
        ]
        for limit, window in bad_cases:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_timestamp_raises(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        counter.offer(3.0)
        with self.assertRaises(ValueError):
            counter.offer(2.0)

    def test_non_finite_timestamp_raises(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        for ts in (float("nan"), float("-inf")):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                counter.offer(ts)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_report(self) -> None:
        report = simulate_token_bucket(
            [0.0, 0.0, 0.0, 0.0, 0.5], rate=1.0, capacity=2.0
        )
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, False])
        self.assertEqual(report.allowed, 2)
        self.assertEqual(report.rejected, 3)
        self.assertEqual(report.rejection_rate, 0.6)
        self.assertEqual(report.max_retry_after_s, 1.0)
        self.assertEqual(report.decisions[4].retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        report = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.allowed, 0)
        self.assertEqual(report.rejected, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_all_allowed_trace(self) -> None:
        report = simulate_token_bucket([0.0, 1.0, 2.0], rate=1.0, capacity=1.0)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejection_rate, 0.0)

    def test_invalid_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([1.0, 0.5], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, float("nan")], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_bursty_trace_report(self) -> None:
        report = simulate_sliding_window([0.0, 0.0, 0.0, 10.0], limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 1)
        self.assertEqual(report.rejection_rate, 0.25)
        self.assertEqual(report.max_retry_after_s, 10.0)

    def test_empty_trace(self) -> None:
        report = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.rejection_rate, 0.0)

    def test_invalid_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([2.0, 1.0], limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
