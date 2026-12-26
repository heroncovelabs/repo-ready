import unittest
from dataclasses import FrozenInstanceError

from repo_ready.rate_limit_sim_d26o8a_148 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_up_to_capacity_is_absorbed(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(5)]
        self.assertTrue(all(d.allowed for d in decisions))
        self.assertEqual([d.remaining for d in decisions], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertTrue(all(d.retry_after_s == 0.0 for d in decisions))

    def test_request_beyond_burst_is_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
        for _ in range(5):
            bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)

    def test_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        decision = bucket.request(0.0, cost=4.0)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 6.0))


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_continuous(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0)
        self.assertTrue(bucket.request(0.0, cost=10.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)
        decision = bucket.request(0.25)
        self.assertEqual(decision, Decision(0.25, True, 0.0, 0.0))

    def test_partial_refill_is_denied_with_exact_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=10.0)
        bucket.request(0.0, cost=10.0)
        decision = bucket.request(0.1)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.15)
        self.assertAlmostEqual(decision.remaining, 0.4)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertEqual(decision.remaining, 2.0)
        self.assertEqual(bucket.tokens, 2.0)

    def test_tokens_accumulate_over_idle_time(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=4.0)
        bucket.request(0.0, cost=4.0)
        self.assertFalse(bucket.request(1.0).allowed)
        self.assertTrue(bucket.request(2.0).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        decision = bucket.request(0.0, cost=2.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_s, 1.0)

    def test_waiting_retry_after_allows_request(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        denied = bucket.request(0.0, cost=1.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertTrue(bucket.request(denied.retry_after_s, cost=1.5).allowed)


class TestTokenBucketValidation(unittest.TestCase):
    def test_invalid_rate_raises(self) -> None:
        for bad in (0, -1.0, float("nan"), float("inf"), True, "1"):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)

    def test_invalid_capacity_raises(self) -> None:
        for bad in (0.0, -2.0, float("nan"), None):
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=bad)

    def test_invalid_cost_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for bad in (0.0, -1.0, float("inf")):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                bucket.request(0.0, cost=bad)

    def test_cost_above_capacity_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_non_monotonic_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_non_finite_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for bad in (float("nan"), float("inf")):
            with self.subTest(ts=bad), self.assertRaises(ValueError):
                bucket.request(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        first = window.request(0.0)
        second = window.request(1.0)
        third = window.request(2.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(second, Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(third, Decision(2.0, False, 8.0, 0.0))

    def test_slot_frees_when_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(1.0)
        self.assertFalse(window.request(9.0).allowed)
        self.assertTrue(window.request(10.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        window.request(0.0)
        self.assertFalse(window.request(1.0).allowed)
        self.assertFalse(window.request(4.0).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_invalid_limit_raises(self) -> None:
        for bad in (0, -1, 1.5, True, None):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)

    def test_invalid_window_raises(self) -> None:
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_non_monotonic_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 4)
        self.assertEqual(result.allowed, 2)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 0.5)
        self.assertEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, False]
        )

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)
        self.assertEqual(result.decisions, ())

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(window, [0.0, 1.0, 2.0, 10.0])
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 1)
        self.assertEqual(result.max_retry_after_s, 8.0)

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_invalid_trace_values_raise(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for bad in ([float("nan")], ["0.0"], [True]):
            with self.subTest(trace=bad), self.assertRaises(ValueError):
                simulate(bucket, bad)

    def test_decision_is_frozen(self) -> None:
        decision = Decision(0.0, True, 0.0, 1.0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
