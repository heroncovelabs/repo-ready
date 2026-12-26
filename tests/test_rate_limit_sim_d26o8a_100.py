import unittest

from repo_ready.rate_limit_sim_d26o8a_100 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_starts_full_and_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_denied_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.0)
        self.assertEqual(denied, Decision(0.0, False, 0.5, 0.0))

    def test_retry_after_shrinks_with_refill(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.5)

    def test_refill_precision_allows_exactly_at_refill_time(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.1).allowed)
        allowed = bucket.request(0.25)
        self.assertTrue(allowed)
        self.assertEqual(allowed.retry_after_s, 0.0)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.tokens, 1.0)

    def test_fractional_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        first = bucket.request(0.0, cost=0.4)
        self.assertEqual(first, Decision(0.0, True, 0.0, 0.6))
        second = bucket.request(0.0, cost=0.8)
        self.assertFalse(second.allowed)
        self.assertAlmostEqual(second.retry_after_s, 0.2)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in ((0, 1), (-1.0, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf")), (True, 1)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        bucket = TokenBucket(1.0, 1.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)

    def test_invalid_timestamps(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        for bad in (-0.1, float("nan"), "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.request(bad)  # type: ignore[arg-type]

    def test_non_monotonic_timestamps_rejected(self) -> None:
        bucket = TokenBucket(1.0, 5.0)
        bucket.request(2.0)
        with self.assertRaises(ValueError):
            bucket.request(1.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_allows_up_to_limit_in_window(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        decisions = [counter.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_retry_after_is_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.request(0.0)
        counter.request(0.4)
        denied = counter.request(0.5)
        self.assertEqual(denied, Decision(0.5, False, 0.5, 0.0))

    def test_window_boundary_is_half_open(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.0, 0.0):
            counter.request(t)
        self.assertFalse(counter.request(0.999).allowed)
        allowed = counter.request(1.0)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.remaining, 2.0)

    def test_sliding_slots_free_one_at_a_time(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(counter.request(0.0).allowed)
        self.assertTrue(counter.request(0.5).allowed)
        self.assertFalse(counter.request(0.6).allowed)
        self.assertTrue(counter.request(1.0).allowed)
        self.assertFalse(counter.request(1.2).allowed)
        self.assertTrue(counter.request(1.5).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-1, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, -1.0), (1, float("nan"))):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_and_non_monotonic_timestamps(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.request(-1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)


class TestSimulations(unittest.TestCase):
    def test_token_bucket_burst_trace_stats(self) -> None:
        report = simulate_token_bucket([0.0, 0.0, 0.0, 0.0, 1.0], rate=1.0, capacity=2.0)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, False, True])
        self.assertEqual(report.total, 5)
        self.assertEqual(report.allowed, 3)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertEqual(report.decisions[2].retry_after_s, 1.0)

    def test_sliding_window_trace_stats(self) -> None:
        report = simulate_sliding_window([0.0, 0.1, 0.2, 1.05], limit=2, window_s=1.0)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False, True])
        self.assertEqual(report.denied, 1)
        self.assertEqual(report.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        report = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual((report.total, report.allowed, report.denied, report.rejection_rate), (0, 0, 0, 0.0))
        self.assertEqual(report.decisions, ())

    def test_sliding_window_trace_rejects_non_monotonic_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0, 1.0, 0.5], limit=2, window_s=1.0)

    def test_simulation_rejects_bad_trace_and_params(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([1.0, 0.5], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=-1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=1.0, capacity=1.0, cost=0.0)


if __name__ == "__main__":
    unittest.main()
