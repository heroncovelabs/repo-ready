import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d25o5_100 import (
    LimitDecision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(decisions[5], LimitDecision(False, 1.0, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0)
        self.assertEqual(bucket.request(0.0, cost=10.0), LimitDecision(True, 0.0, 0.0))
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        self.assertEqual(denied.retry_after_s, 0.25)
        allowed = bucket.request(0.5)
        self.assertEqual(allowed, LimitDecision(True, 0.0, 0.0))

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        self.assertEqual(bucket.request(0.0, cost=3.0).remaining, 0.0)
        self.assertEqual(bucket.request(1000.0).remaining, 2.0)
        self.assertEqual(bucket.request(1000.0).remaining, 1.0)

    def test_retry_after_for_larger_cost(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=4.0)
        bucket.request(0.0, cost=3.0)
        decision = bucket.request(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.25)
        self.assertEqual(decision.remaining, 1.0)

    def test_retry_after_is_exact_refill_point(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.5)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_rejected_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.5).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_decision_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            LimitDecision(True, 0.0, 1.0).allowed = False  # type: ignore[misc]

    def test_invalid_rate_and_capacity(self) -> None:
        bad = (0, -1.0, float("nan"), float("inf"), True, "1", None)
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=value, capacity=1.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=value)  # type: ignore[arg-type]

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 2.5, float("nan")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for now in (float("nan"), float("inf"), "0", None):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.request(now)  # type: ignore[arg-type]

    def test_backwards_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=60.0)
        decisions = [counter.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_retry_after_from_previous_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(counter.request(0.0), LimitDecision(True, 0.0, 1.0))
        self.assertEqual(counter.request(1.0), LimitDecision(True, 0.0, 0.0))
        denied = counter.request(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 13.0)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(counter.request(15.0).allowed)

    def test_weighted_estimate_allows_after_partial_decay(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        self.assertFalse(counter.request(14.0).allowed)
        self.assertTrue(counter.request(15.0).allowed)

    def test_window_reset_after_idle_gap(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(0.0)
        decision = counter.request(20.0)
        self.assertEqual(decision, LimitDecision(True, 0.0, 1.0))

    def test_invalid_parameters(self) -> None:
        for limit in (0, -3, 1.5, True, "2"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -1.0, float("nan"), float("inf"), False):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)  # type: ignore[arg-type]

    def test_backwards_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)
        with self.assertRaises(ValueError):
            counter.request(float("nan"))


class TestSimulate(unittest.TestCase):
    def test_token_bucket_trace_report(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=2.0), [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 2)
        self.assertEqual(report.rejection_rate, 0.4)
        self.assertEqual(report.max_retry_after_s, 1.0)
        self.assertEqual(report.rejected_timestamps, (0.0, 0.5))
        self.assertEqual(report.timestamps, (0.0, 0.0, 0.0, 0.5, 1.0))

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual(report.allowed, 0)
        self.assertEqual(report.rejected, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.max_retry_after_s, 0.0)

    def test_sliding_window_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=1, window_s=5.0), [0.0, 1.0, 5.0, 10.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, False, False, True])
        self.assertEqual(report.rejected_timestamps, (1.0, 5.0))
        self.assertEqual(report.rejection_rate, 0.5)

    def test_rejects_out_of_order_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [1.0, 0.5])

    def test_rejects_malformed_trace_entry(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, float("nan")])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), ["0.0"])


if __name__ == "__main__":
    unittest.main()
