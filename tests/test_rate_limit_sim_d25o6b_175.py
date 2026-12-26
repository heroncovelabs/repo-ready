import unittest

from repo_ready.rate_limit_sim_d25o6b_175 import (
    Decision,
    SimulationReport,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(decisions[5], Decision(False, 0.0, 0.5, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0, initial_tokens=0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        allowed = bucket.request(0.5)
        self.assertEqual(allowed, Decision(True, 0.5, 0.0, 0.0))

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0, initial_tokens=0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)
        self.assertEqual([bucket.request(100.0).remaining for _ in range(2)], [1.0, 0.0])

    def test_fractional_cost_and_retry_after(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0, initial_tokens=0.5)
        decision = bucket.request(0.0, cost=1.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)
        self.assertAlmostEqual(decision.remaining, 0.5)
        later = bucket.request(0.25, cost=1.5)
        self.assertTrue(later.allowed)
        self.assertAlmostEqual(later.remaining, 0.0)

    def test_default_start_and_custom_start(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.0, start=10.0)
        self.assertFalse(bucket.request(10.5).allowed)
        self.assertTrue(bucket.request(11.5).allowed)

    def test_denied_request_does_not_spend_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, initial_tokens=0.5)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(0.5).allowed)

    def test_invalid_parameters(self) -> None:
        bad_numbers = [0, -1.0, float("nan"), float("inf"), True, "1"]
        for bad in bad_numbers:
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate=bad, capacity=1.0)
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=bad)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=-0.1)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, start=float("nan"))

    def test_invalid_request_inputs(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(float("inf"))
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.request(0.0)
        second = counter.request(1.0)
        third = counter.request(2.0)
        self.assertEqual(first, Decision(True, 0.0, 0.0, 1.0))
        self.assertEqual(second, Decision(True, 1.0, 0.0, 0.0))
        self.assertEqual(third, Decision(False, 2.0, 8.0, 0.0))

    def test_window_slides_and_frees_slots(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        self.assertTrue(counter.request(10.0).allowed)
        denied = counter.request(10.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(counter.request(11.0).allowed)

    def test_invalid_parameters(self) -> None:
        for bad in (0, -1, 1.5, True, "2"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(window_s=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_aggregates(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        report = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
        self.assertIsInstance(report, SimulationReport)
        self.assertEqual(report.total, 6)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.rejected, 3)
        self.assertEqual(report.rejection_rate, 0.5)
        self.assertEqual(
            [d.allowed for d in report.decisions],
            [True, True, False, False, True, False],
        )
        self.assertAlmostEqual(report.decisions[2].retry_after_s, 1.0)
        self.assertAlmostEqual(report.decisions[3].retry_after_s, 0.5)

    def test_sliding_window_trace(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=2.0)
        report = simulate_trace(counter, [0.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, False, True])
        self.assertEqual(report.rejected, 1)

    def test_empty_trace(self) -> None:
        report = simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(report.total, 0)
        self.assertEqual(report.allowed, 0)
        self.assertEqual(report.rejected, 0)
        self.assertEqual(report.rejection_rate, 0.0)
        self.assertEqual(report.decisions, ())

    def test_invalid_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, float("nan")])
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, "1.0"])
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [True])
        self.assertEqual(bucket.request(0.0).allowed, True)


if __name__ == "__main__":
    unittest.main()
