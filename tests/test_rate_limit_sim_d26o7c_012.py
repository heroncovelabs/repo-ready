import unittest

from repo_ready.rate_limit_sim_d26o7c_012 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 1.0, 0.0))

    def test_burst_then_steady_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 1.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, True])
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.denied, 1)


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_and_retry_after(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.5)
        allowed = bucket.request(0.5)
        self.assertEqual(allowed, Decision(0.5, True, 0.0, 0.0))

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(100.0)
        self.assertEqual(bucket.tokens, 1.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        decision = bucket.request(0.0, cost=0.5)
        self.assertEqual(decision, Decision(0.0, True, 0.0, 0.5))
        self.assertEqual(bucket.request(0.0, cost=0.5).remaining, 0.0)
        self.assertEqual(bucket.request(0.25, cost=0.5).retry_after_s, 0.25)

    def test_start_offset_is_respected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start_s=10.0)
        self.assertTrue(bucket.request(10.0).allowed)
        self.assertEqual(bucket.request(10.5).retry_after_s, 0.5)

    def test_cost_exceeding_capacity_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_window_limits_then_slides(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.request(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(window.request(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(window.request(2.0), Decision(2.0, False, 8.0, 0.0))
        self.assertTrue(window.request(10.0).allowed)
        self.assertFalse(window.request(10.5).allowed)
        self.assertEqual(window.in_window, 2)

    def test_retry_after_points_at_oldest_admitted(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(1.0)
        self.assertEqual(window.request(9.5).retry_after_s, 0.5)

    def test_denied_requests_do_not_occupy_slots(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertFalse(window.request(4.0).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_boundary_is_half_open(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        window.request(0.0)
        self.assertFalse(window.request(1.999).allowed)
        self.assertTrue(window.request(2.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 0.0, 0.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 3)
        self.assertEqual(result.allowed, 1)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 3)
        self.assertEqual(len(result.decisions), 3)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.denied, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_bursty_trace_against_window(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(window, [0.0, 0.1, 0.2, 0.3, 1.1, 1.2])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, True, True])
        self.assertEqual(result.denied, 1)
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 0.7)

    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1.0), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [2.0, 1.0])

    def test_timestamp_before_start_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start_s=5.0).request(4.0)

    def test_non_finite_or_malformed_timestamps_raise(self) -> None:
        for bad in (float("nan"), float("inf"), "1.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(SlidingWindowCounter(limit=1, window_s=1.0), [bad])


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        for rate in (0, -1.0, float("nan"), float("inf"), "2", True):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)
        for capacity in (0.0, -2.0, float("nan"), None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_bad_start_and_cost(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1.0, start_s=float("nan"))
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for cost in (0.0, -1.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_window_rejects_bad_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window_s in (0.0, -1.0, float("inf")):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)


if __name__ == "__main__":
    unittest.main()
