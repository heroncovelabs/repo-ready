import unittest

from repo_ready.rate_limit_sim_d26o7a_060 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_admits_capacity_burst_at_one_instant(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_burst_then_denial_reports_remaining_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        first = bucket.request(0.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.0)

    def test_idle_time_refills_only_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        for _ in range(3):
            bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)

    def test_sliding_window_admits_full_limit_burst(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [counter.request(1.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_weighted_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0)
        self.assertTrue(bucket.request(0.0, cost=6.0).allowed)
        self.assertFalse(bucket.request(0.0, cost=5.0).allowed)
        self.assertTrue(bucket.request(0.0, cost=4.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t += 0.1
        decision = bucket.request(t)
        self.assertTrue(decision.allowed)

    def test_partial_refill_is_denied_then_admitted_after_remaining_time(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertTrue(bucket.request(0.5).allowed)

    def test_rate_0_3_refill_admits_at_retry_after(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_rate_1_1_refills_admit_at_exact_intervals(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        t = 0.0
        self.assertTrue(bucket.request(t).allowed)
        for _ in range(50):
            t += 1.0 / 1.1
            self.assertTrue(bucket.request(t).allowed)

    def test_large_timestamps_do_not_lose_last_digit(self) -> None:
        base = 1.7e9
        bucket = TokenBucket(rate=0.3, capacity=1.0, start=base)
        self.assertTrue(bucket.request(base).allowed)
        t = base
        for _ in range(20):
            t += 0.1
            decision = bucket.request(t)
            if not decision.allowed:
                t += decision.retry_after_s
                self.assertTrue(bucket.request(t).allowed)

    def test_repeated_requests_at_same_time_do_not_mint_tokens(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0, start=1.7e9)
        bucket.request(1.7e9)
        for _ in range(1000):
            self.assertFalse(bucket.request(1.7e9).allowed)

    def test_sliding_window_boundary_admission_at_large_timestamps(self) -> None:
        base = 1.7e9
        counter = SlidingWindowCounter(limit=1, window_s=0.3, start=base)
        self.assertTrue(counter.request(base + 0.01).allowed)
        denied = counter.request(base + 0.02)
        self.assertFalse(denied.allowed)
        self.assertTrue(counter.request(base + 0.02 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_token_bucket_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_admitted_request_reports_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        decision = bucket.request(0.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_token_bucket_retry_after_is_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0, cost=1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_token_bucket_admits_at_exactly_retry_after(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.0):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate=rate, capacity=1.0, start=1e6)
                bucket.request(1e6)
                denied = bucket.request(1e6 + 0.01)
                self.assertFalse(denied.allowed)
                self.assertTrue(bucket.request(1e6 + 0.01 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_after_points_at_admissible_time(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.request(0.0)
        counter.request(0.0)
        denied = counter.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.request(0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_weights_previous_window(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(8):
            self.assertTrue(counter.request(0.0).allowed)
        # Half-way into the next window the previous count (8) weighs 4, so
        # six more requests fit under the limit of 10 and the seventh does not.
        admitted = [counter.request(1.5).allowed for _ in range(7)]
        self.assertEqual(admitted, [True] * 6 + [False])

    def test_sliding_window_retry_after_when_current_window_is_full(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for _ in range(3):
            counter.request(0.2)
        denied = counter.request(0.4)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.request(0.4 + denied.retry_after_s).allowed)


class TestTraceSimulation(unittest.TestCase):
    def test_token_bucket_trace_returns_decisions_and_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate_token_bucket(rate=1.0, capacity=2.0, trace=trace)
        self.assertEqual(len(result.decisions), 6)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.5)
        self.assertGreater(result.decisions[2].retry_after_s, 0.0)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_sliding_window_trace_with_costs(self) -> None:
        trace = [(0.0, 2.0), (0.1, 2.0), (0.2, 1.0)]
        result = simulate_sliding_window(limit=3, window_s=1.0, trace=trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertEqual(result.stats.denied, 1)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate_token_bucket(rate=1.0, capacity=1.0, trace=[])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [i * 0.07 for i in range(200)]
        a = simulate_sliding_window(limit=5, window_s=0.5, trace=trace)
        b = simulate_sliding_window(limit=5, window_s=0.5, trace=trace)
        self.assertEqual(a, b)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)

    def test_token_bucket_rejects_cost_above_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3.0)

    def test_token_bucket_rejects_non_positive_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0.0)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, float("nan")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_monotonic_timestamps_are_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.9)
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.request(5.0)
        with self.assertRaises(ValueError):
            counter.request(4.9)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(rate=1.0, capacity=1.0, trace=[1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate_sliding_window(limit=1, window_s=1.0, trace=[1.0, 0.5])

    def test_non_finite_timestamps_are_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for t in (float("nan"), float("inf")):
            with self.subTest(t=t), self.assertRaises(ValueError):
                bucket.request(t)

    def test_timestamp_before_start_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(rate=1.0, capacity=1.0, trace=[0.0], start=1.0)


if __name__ == "__main__":
    unittest.main()
