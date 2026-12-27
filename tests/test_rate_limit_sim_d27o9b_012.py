import unittest

from repo_ready.rate_limit_sim_d27o9b_012 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_full_bucket_absorbs_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.4).allowed)
        decision = bucket.try_acquire(0.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(100.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_computation(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertAlmostEqual(denied.remaining, 0.4)
        self.assertTrue(bucket.try_acquire(0.25).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        self.assertAlmostEqual(bucket.tokens, 0.5)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decision = bucket.try_acquire(0.0, cost=3.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)
        denied = bucket.try_acquire(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_cost_above_capacity_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in ((0, 1.0), (-1.0, 1.0), (1.0, 0), (float("nan"), 1.0), (1.0, float("inf")), ("1", 1.0), (True, 1.0)):
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_initial_tokens(self) -> None:
        for initial in (-0.5, 3.0, float("nan")):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=2.0, initial_tokens=initial)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for bad in (float("nan"), float("inf"), "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bucket.try_acquire(bad)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        second = counter.try_acquire(1.0)
        self.assertTrue(second.allowed)
        self.assertEqual(second.remaining, 0.0)
        denied = counter.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_retry_after_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(4.0)
        denied = counter.try_acquire(6.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 3.5)

    def test_window_slides(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        self.assertFalse(counter.try_acquire(4.9).allowed)
        self.assertTrue(counter.try_acquire(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in ((0, 1.0), (-2, 1.0), (1.5, 1.0), (True, 1.0), (1, 0.0), (1, float("nan"))):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(3.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(2.0)


class TestSimulateTokenBucket(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate_token_bucket(trace, rate=1.0, capacity=2.0)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.denied, 3)
        self.assertAlmostEqual(result.rejection_rate, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.rejection_rate, 0.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate=1.0, capacity=1.0)

    def test_equal_timestamps_are_accepted(self) -> None:
        result = simulate_token_bucket([1.0, 1.0], rate=1.0, capacity=1.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, False])

    def test_invalid_parameters_fail_through_simulation(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=1.0, capacity=-1.0)

    def test_malformed_trace_entry_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, None], rate=1.0, capacity=1.0)  # type: ignore[list-item]


class TestSimulateSlidingWindow(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.5, 1.0, 10.0, 10.2]
        result = simulate_sliding_window(trace, limit=2, window_s=5.0)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, True])
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.denied, 1)
        self.assertAlmostEqual(result.rejection_rate, 0.2)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 4.0)

    def test_denied_request_not_recorded(self) -> None:
        result = simulate_sliding_window([0.0, 1.0, 5.0], limit=1, window_s=5.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])

    def test_invalid_parameters_fail_through_simulation(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=1, window_s=0.0)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=1, window_s=1.0)
        self.assertEqual(result.total, 0)
        self.assertEqual(result.denied, 0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([1.0, 0.5], limit=1, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
