import unittest

from repo_ready.rate_limit_sim_d26o7c_200 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_starts_full_and_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.consume(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_decision_fields(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.consume(0.0).allowed)
        denied = bucket.consume(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        for _ in range(3):
            bucket.consume(0.0)
        # 0.25 s at 2 tokens/s refills exactly 0.5 tokens.
        self.assertFalse(bucket.consume(0.25).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)
        allowed = bucket.consume(0.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.consume(0.0)
        decision = bucket.consume(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_for_larger_cost(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=5.0)
        bucket.consume(0.0, cost=5.0)
        denied = bucket.consume(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertEqual(denied.remaining, 0.0)
        self.assertTrue(bucket.consume(0.75, cost=3.0).allowed)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.consume(0.0, cost=2.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in ((0, 1), (-1.0, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_cost_and_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.consume(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.consume(float("nan"))
        with self.assertRaises(ValueError):
            bucket.consume("0.0")  # type: ignore[arg-type]

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.consume(5.0)
        with self.assertRaises(ValueError):
            bucket.consume(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(counter.request(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(counter.request(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertEqual(counter.request(2.0), Decision(2.0, False, 8.0, 0.0))

    def test_window_slides_and_frees_slot(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        self.assertFalse(counter.request(9.9).allowed)
        # At t=10 the request at t=0 has left the trailing window.
        self.assertTrue(counter.request(10.0).allowed)
        self.assertFalse(counter.request(10.5).allowed)

    def test_retry_after_points_at_oldest_blocker(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=4.0)
        for t in (0.0, 1.0, 2.0):
            counter.request(t)
        denied = counter.request(2.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(counter.request(4.0).allowed)

    def test_denied_requests_are_not_counted(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(counter.request(0.0).allowed)
        self.assertFalse(counter.request(1.0).allowed)
        self.assertFalse(counter.request(2.0).allowed)
        self.assertTrue(counter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, float("nan"))):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)


class TestSimulations(unittest.TestCase):
    def test_token_bucket_burst_trace_stats(self) -> None:
        report = simulate_token_bucket([0.0, 0.0, 0.0, 0.0, 1.0], rate=1.0, capacity=2.0)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertAlmostEqual(report.decisions[2].retry_after_s, 1.0)

    def test_sliding_window_trace_stats(self) -> None:
        report = simulate_sliding_window([0.0, 1.0, 2.0, 3.0, 10.0], limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual((report.allowed, report.denied), (3, 2))
        self.assertAlmostEqual(report.rejection_rate, 0.4)

    def test_empty_trace(self) -> None:
        report = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(report.decisions, ())
        self.assertEqual((report.allowed, report.denied, report.rejection_rate), (0, 0, 0.0))
        report = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(report.decisions, ())

    def test_simulation_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 1.0, 0.5], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=1.0, capacity=1.0, cost=-1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([2.0, 1.0], limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
