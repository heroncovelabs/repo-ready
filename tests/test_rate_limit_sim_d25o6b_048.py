import unittest

from repo_ready.rate_limit_sim_d25o6b_048 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_request_reports_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.1).allowed)  # 0.4 tokens refilled
        decision = bucket.request(0.125)  # 0.5 tokens refilled in total
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.125)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.request(1000.0).remaining, 0.0)

    def test_retry_after_is_exact_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertTrue(bucket.request(denied.retry_after_s).allowed)

    def test_cost_spends_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decision = bucket.request(0.0, cost=3.0)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 2.0))
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_denied_request_does_not_spend_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertEqual(bucket.request(1.0).remaining, 0.0)

    def test_invalid_parameters(self) -> None:
        bad = [
            (0.0, 1.0),
            (-1.0, 1.0),
            (1.0, 0.0),
            (1.0, -2.0),
            (float("nan"), 1.0),
            (1.0, float("inf")),
            (True, 1.0),
            ("1", 1.0),
        ]
        for rate, capacity in bad:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=capacity)

    def test_invalid_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 2.5):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_non_monotonic_and_invalid_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        for bad in (float("nan"), float("inf"), None, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.request(bad)  # type: ignore[arg-type]


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_deny(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        first = window.request(0.0)
        second = window.request(0.0)
        third = window.request(0.0)
        self.assertEqual(first, Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(second, Decision(0.0, True, 0.0, 0.0))
        self.assertEqual(third, Decision(0.0, False, 10.0, 0.0))

    def test_retry_after_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(4.0)
        denied = window.request(7.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 3.0)
        self.assertTrue(window.request(10.0).allowed)

    def test_window_boundary_is_exclusive(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(4.999).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        window.request(0.0)
        self.assertFalse(window.request(1.0).allowed)
        self.assertTrue(window.request(2.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window_s in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, float("nan"))):
            with self.subTest(limit=limit, window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=window_s)  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_raises(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 3)
        self.assertEqual(result.stats.rejection_rate, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_out_of_order_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [1.0, 0.5])


if __name__ == "__main__":
    unittest.main()
