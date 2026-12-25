import unittest

from repo_ready.rate_limit_sim_d25o5_160 import (
    Decision,
    SimulationStats,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        # rate=1 token/s, capacity=3: three requests at t=0 are absorbed.
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        results = [bucket.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.remaining for d in results], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(results[3].retry_after_s, 1.0)
        self.assertEqual(results[0].retry_after_s, 0.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertEqual(bucket.tokens, 0.0)

    def test_capacity_caps_refill(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        # A long idle period refills only up to capacity.
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.tokens, 1.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_and_retry_after(self) -> None:
        # rate=2 tokens/s; after draining, 0.25 s gives 0.5 tokens.
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)

    def test_request_allowed_exactly_when_refilled(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.25).allowed)
        self.assertTrue(bucket.request(0.5).allowed)

    def test_fractional_refill_accumulates(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        # Refill is 4 tokens/s: 0.4 tokens at t=0.1, 0.8 at t=0.2, 1.2 at t=0.3.
        self.assertFalse(bucket.request(0.1).allowed)
        self.assertFalse(bucket.request(0.2).allowed)
        third = bucket.request(0.3)
        self.assertTrue(third.allowed)
        self.assertAlmostEqual(third.remaining, 0.2)

    def test_variable_cost(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decision = bucket.request(0.0, cost=3.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)
        denied = bucket.request(0.0, cost=3.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_start_offset(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0, start=10.0)
        self.assertEqual(bucket.last_timestamp, 10.0)
        self.assertTrue(bucket.request(10.0).allowed)
        self.assertFalse(bucket.request(10.5).allowed)
        self.assertTrue(bucket.request(11.0).allowed)


class TestSlidingWindow(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        first = counter.request(0.0)
        second = counter.request(1.0)
        third = counter.request(2.0)
        self.assertEqual([first.allowed, second.allowed, third.allowed], [True, True, False])
        self.assertEqual(first.remaining, 1.0)
        self.assertEqual(second.remaining, 0.0)
        # Oldest allowed request (t=0) leaves the window at t=10.
        self.assertEqual(third.retry_after_s, 8.0)

    def test_window_slides_and_frees_slot(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        self.assertTrue(counter.request(10.0).allowed)
        self.assertEqual(counter.in_window(10.0), 2)
        self.assertEqual(counter.in_window(11.0), 1)

    def test_retry_after_points_at_next_free_slot(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        counter.request(0.0)
        denied = counter.request(4.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertTrue(counter.request(5.0).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=10.0)
        counter.request(0.0)
        counter.request(1.0)
        counter.request(2.0)
        self.assertEqual(counter.in_window(2.0), 1)


class TestSimulators(unittest.TestCase):
    def test_token_bucket_trace_stats(self) -> None:
        trace = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1.0, 1.0)]
        decisions, stats = simulate_token_bucket(trace, rate=1.0, capacity=3.0)
        self.assertEqual(
            [d.allowed for d in decisions], [True, True, True, False, True]
        )
        self.assertIsInstance(decisions[0], Decision)
        self.assertEqual(
            stats,
            SimulationStats(
                total=5,
                allowed=4,
                rejected=1,
                rejection_rate=0.2,
                max_retry_after_s=1.0,
            ),
        )

    def test_sliding_window_trace_stats(self) -> None:
        trace = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (10.0, 1.0)]
        decisions, stats = simulate_sliding_window(trace, limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in decisions], [True, True, False, True])
        self.assertEqual(stats.rejected, 1)
        self.assertEqual(stats.allowed, 3)
        self.assertEqual(stats.max_retry_after_s, 8.0)
        self.assertAlmostEqual(stats.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        decisions, stats = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(decisions, [])
        self.assertEqual(stats, SimulationStats(0, 0, 0, 0.0, 0.0))

    def test_generator_trace_accepted(self) -> None:
        trace = ((float(i), 1.0) for i in range(3))
        _, stats = simulate_sliding_window(trace, limit=3, window_s=1.0)
        self.assertEqual(stats.allowed, 3)

    def test_all_rejected_rate(self) -> None:
        trace = [(0.0, 1.0), (0.0, 1.0)]
        _, stats = simulate_token_bucket(trace, rate=1.0, capacity=1.0)
        self.assertEqual(stats.rejected, 1)
        self.assertEqual(stats.rejection_rate, 0.5)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        bad = (0, -1.0, float("nan"), float("inf"), True, "1")
        for value in bad:
            with self.subTest(rate=value), self.assertRaises(ValueError):
                TokenBucket(rate=value, capacity=1.0)  # type: ignore[arg-type]
            with self.subTest(capacity=value), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=value)  # type: ignore[arg-type]

    def test_token_bucket_rejects_cost_out_of_range(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 3.0):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)

    def test_token_bucket_rejects_non_monotonic_timestamps(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_token_bucket_rejects_non_finite_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for ts in (float("nan"), float("inf"), None):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.request(ts)  # type: ignore[arg-type]

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        for limit in (0, -2, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]
        for window in (0.0, -1.0, float("nan")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_sliding_window_rejects_non_monotonic_timestamps(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            counter.request(2.0)

    def test_sliding_window_rejects_cost_other_than_one(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.request(0.0, cost=2.0)

    def test_simulators_reject_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([], limit=0, window_s=1.0)

    def test_simulators_reject_malformed_trace(self) -> None:
        malformed = (
            [(0.0,)],
            [(0.0, 1.0, 2.0)],
            ["ab"],
            [(float("nan"), 1.0)],
            [(0.0, 0.0)],
        )
        for trace in malformed:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate_token_bucket(trace, rate=1.0, capacity=1.0)

    def test_simulators_reject_non_monotonic_trace(self) -> None:
        trace = [(0.0, 1.0), (2.0, 1.0), (1.0, 1.0)]
        with self.assertRaises(ValueError):
            simulate_token_bucket(trace, rate=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window(trace, limit=5, window_s=1.0)


if __name__ == "__main__":
    unittest.main()
