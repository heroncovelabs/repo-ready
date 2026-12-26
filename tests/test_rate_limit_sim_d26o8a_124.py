import unittest

from repo_ready.rate_limit_sim_d26o8a_124 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.allow(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(decisions[3], Decision(0.0, False, 1.0, 0.0))

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=5.0, capacity=2.0)
        self.assertEqual(bucket.allow(0.0), Decision(0.0, True, 0.0, 1.0))

    def test_large_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0)
        self.assertEqual(bucket.allow(0.0, cost=4.0), Decision(0.0, True, 0.0, 0.0))


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_and_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0)
        bucket.allow(0.0, cost=4.0)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        admitted = bucket.allow(0.5)
        self.assertTrue(admitted.allowed)
        self.assertAlmostEqual(admitted.remaining, 0.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        decision = bucket.allow(100.0)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(bucket.tokens, 1.0)

    def test_fractional_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=1.0)
        bucket.allow(0.0)
        self.assertFalse(bucket.allow(0.05).allowed)
        self.assertTrue(bucket.allow(0.1).allowed)

    def test_start_offset_is_respected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, start=10.0)
        self.assertTrue(bucket.allow(10.0).allowed)
        with self.assertRaises(ValueError):
            bucket.allow(9.0)


class TestRetryAfterComputation(unittest.TestCase):
    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        bucket.allow(0.0)
        decision = bucket.allow(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_sliding_window_retry_after_is_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.allow(0.0)
        counter.allow(1.0)
        denied = counter.allow(2.0)
        self.assertEqual(denied, Decision(2.0, False, 8.0, 0.0))

    def test_retry_after_admits_request_when_waited(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertTrue(bucket.allow(denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_limit_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(counter.allow(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(counter.allow(1.0), Decision(1.0, True, 0.0, 0.0))
        self.assertFalse(counter.allow(2.0).allowed)
        self.assertEqual(counter.count, 2)

    def test_window_slides_and_expires_old_events(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.allow(0.0)
        counter.allow(1.0)
        self.assertTrue(counter.allow(10.0).allowed)
        self.assertEqual(counter.count, 2)

    def test_event_exactly_on_boundary_expires(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5.0)
        counter.allow(0.0)
        self.assertFalse(counter.allow(4.999).allowed)
        self.assertTrue(counter.allow(5.0).allowed)

    def test_no_burst_absorption_beyond_limit(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        allowed = [counter.allow(0.5).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, False, False])


class TestSimulations(unittest.TestCase):
    def test_token_bucket_trace_stats(self) -> None:
        result = simulate_token_bucket(
            [0.0, 0.0, 0.0, 0.0, 0.0], rate_per_s=1.0, capacity=2.0
        )
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.rejected, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.6)
        self.assertEqual(len(result.decisions), 5)
        self.assertEqual(result.decisions[2].retry_after_s, 1.0)

    def test_sliding_window_trace_stats(self) -> None:
        result = simulate_sliding_window([0.0, 1.0, 2.0, 10.0], limit=2, window_s=10.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.25)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate_per_s=1.0, capacity=1.0)
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_non_monotonic_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate_per_s=1.0, capacity=5.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([3.0, 2.0], limit=5, window_s=1.0)

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0, float("nan")], limit=1, window_s=1.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_bad_rate_and_capacity(self) -> None:
        bad = [0, -1.0, float("inf"), float("nan"), True, "1", None]
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=value, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate_per_s=1.0, capacity=value)

    def test_token_bucket_rejects_bad_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        for cost in (0.0, -1.0, 2.5, float("nan")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.allow(0.0, cost=cost)

    def test_token_bucket_rejects_non_monotonic_time(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)

    def test_sliding_window_rejects_bad_limit_and_window(self) -> None:
        for limit in (0, -1, 1.5, True, "2"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window in (0, -2.0, float("inf"), False):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_sliding_window_rejects_non_monotonic_time(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.allow(2.0)
        with self.assertRaises(ValueError):
            counter.allow(1.0)

    def test_non_numeric_timestamp_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            counter.allow("1.0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
