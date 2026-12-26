import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d26o8b_100 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=10.0)
        for _ in range(10):
            bucket.request(0.0)
        # 0.25 s at 4 tokens/s refills exactly one token.
        self.assertTrue(bucket.request(0.25).allowed)
        self.assertFalse(bucket.request(0.25).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_fractional_cost_and_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0, cost=0.5).allowed)
        denied = bucket.request(0.0, cost=1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(0.5, cost=1.0).allowed)

    def test_retry_after_then_retry_succeeds(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        # 0.4 tokens refilled by t=0.1, so 0.6 more are needed at 4 tokens/s.
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_decision_is_frozen(self) -> None:
        decision = TokenBucket(1.0, 1.0).request(0.0)
        self.assertIsInstance(decision, Decision)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]

    def test_invalid_parameters(self) -> None:
        for rate, capacity in ((0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (1.0, 0), (1.0, float("inf")), (True, 1.0)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0, -1.0, float("nan"), 3.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for bad in (float("nan"), float("inf"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.request(bad)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        results = [window.request(1.0).allowed for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_window_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(5.0).allowed)
        self.assertFalse(window.request(9.0).allowed)
        # The request at t=0 leaves the window once t - 0 >= 10.
        decision = window.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(4.0)
        denied = window.request(6.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 4.0)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(window.request(6.0 + denied.retry_after_s).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertFalse(window.request(2.0).allowed)
        self.assertTrue(window.request(10.0).allowed)

    def test_weighted_cost_retry_after(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=10.0)
        window.request(0.0, cost=2.0)
        window.request(3.0, cost=2.0)
        denied = window.request(4.0, cost=3.0)
        self.assertFalse(denied.allowed)
        # Freeing the t=0 entry leaves 2 units used, so 3 more fit.
        self.assertEqual(denied.retry_after_s, 6.0)
        self.assertTrue(window.request(10.0, cost=3.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1.0), (-2, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, float("nan"))):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)  # type: ignore[arg-type]

    def test_invalid_cost_and_timestamps(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        with self.assertRaises(ValueError):
            window.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            window.request(0.0, cost=3)
        with self.assertRaises(ValueError):
            window.request(float("inf"))
        window.request(5.0)
        with self.assertRaises(ValueError):
            window.request(4.0)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True])
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)
        # The third request at t=0 needs a full token at rate 1/s.
        self.assertAlmostEqual(result.longest_retry_after_s, 1.0)

    def test_costs_length_must_match(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 1.0), [0.0, 1.0], [1.0])

    def test_costs_applied_per_request(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        result = simulate_trace(window, [0.0, 1.0, 2.0], [2.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False])

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.longest_retry_after_s, 0.0)

    def test_all_allowed_trace(self) -> None:
        result = simulate_trace(SlidingWindowCounter(5, 1.0), [0.0, 0.1, 0.2])
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.longest_retry_after_s, 0.0)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(1.0, 1.0), [0.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
