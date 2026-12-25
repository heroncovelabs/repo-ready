import math
import unittest

from repo_ready.rate_limit_sim_d25o2_087 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual([d.remaining for d in decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])

    def test_denied_request_does_not_spend_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.5).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_bucket_starts_full(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        first = bucket.request(100.0)
        self.assertEqual(first, Decision(100.0, True, 0.0, 2.0))


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0)
        for _ in range(10):
            bucket.request(0.0)
        # 0.25 s at 2 tokens/s refills 0.5 tokens: not enough for one request.
        denied = bucket.request(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        # Reaching 1.0 token at t=0.5 allows exactly one request.
        allowed = bucket.request(0.5)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 2.0)
        # Still at most capacity afterwards: 3 burst, 4th denied.
        later = [bucket.request(1000.0) for _ in range(3)]
        self.assertEqual([d.allowed for d in later], [True, True, False])

    def test_cost_greater_than_one(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4.0)
        first = bucket.request(0.0, cost=3.0)
        self.assertTrue(first.allowed)
        self.assertAlmostEqual(first.remaining, 1.0)
        second = bucket.request(0.0, cost=2.0)
        self.assertFalse(second.allowed)
        self.assertAlmostEqual(second.retry_after_s, 1.0)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)
        self.assertEqual(denied.remaining, 0.0)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)


class TestTokenBucketSimulation(unittest.TestCase):
    def test_bursty_trace_counts(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.5, 2.0]
        result = simulate_token_bucket(trace, rate=1.0, capacity=3.0)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, True, False, True])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[5].retry_after_s, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate_token_bucket([], rate=1.0, capacity=1.0)
        self.assertEqual(result.decisions, ())
        self.assertEqual((result.allowed, result.denied), (0, 0))
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_all_allowed_trace(self) -> None:
        result = simulate_token_bucket([0.0, 1.0, 2.0], rate=1.0, capacity=1.0)
        self.assertEqual((result.allowed, result.denied), (3, 0))
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_accepts_generator_trace(self) -> None:
        result = simulate_token_bucket((t * 0.5 for t in range(4)), rate=1.0, capacity=1.0)
        self.assertEqual(len(result.decisions), 4)

    def test_cost_is_forwarded(self) -> None:
        result = simulate_token_bucket([0.0, 0.0], rate=1.0, capacity=2.0, cost=2.0)
        self.assertEqual([d.allowed for d in result.decisions], [True, False])


class TestSlidingWindow(unittest.TestCase):
    def test_window_counts_and_eviction(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertEqual(counter.request(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(counter.request(0.5), Decision(0.5, True, 0.0, 0.0))
        denied = counter.request(0.9)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.1)
        self.assertEqual(denied.remaining, 0.0)
        # At t=1.0 the request at 0.0 has left the window (0.0, 1.0] boundary.
        self.assertTrue(counter.request(1.0).allowed)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=2.0)
        counter.request(3.0)
        denied = counter.request(3.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_simulation_counts(self) -> None:
        trace = [0.0, 0.5, 0.9, 1.0, 1.5, 2.5]
        result = simulate_sliding_window(trace, limit=2, window_s=1.0)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, True, True, True])
        self.assertEqual((result.allowed, result.denied), (5, 1))
        self.assertAlmostEqual(result.rejection_rate, 1 / 6)
        self.assertAlmostEqual(result.max_retry_after_s, 0.1)

    def test_empty_trace(self) -> None:
        result = simulate_sliding_window([], limit=3, window_s=1.0)
        self.assertEqual((result.allowed, result.denied), (0, 0))
        self.assertEqual(result.rejection_rate, 0.0)


class TestTraceValidation(unittest.TestCase):
    def test_non_monotonic_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0, 2.0, 1.0], rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([1.0, 0.5], limit=1, window_s=1.0)

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate_sliding_window([1.0, 1.0], limit=2, window_s=1.0)
        self.assertEqual(result.allowed, 2)

    def test_non_finite_timestamp_raises(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate_token_bucket([bad], rate=1.0, capacity=1.0)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate_sliding_window([bad], limit=1, window_s=1.0)

    def test_non_numeric_timestamp_raises(self) -> None:
        for bad in ("1.0", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(1.0, 1.0).request(bad)  # type: ignore[arg-type]

    def test_text_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket("0.0", rate=1.0, capacity=1.0)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate_and_capacity(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate, 1.0)
        for capacity in (0.0, -2.0, math.nan, math.inf, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(1.0, capacity)  # type: ignore[arg-type]

    def test_token_bucket_rejects_bad_cost(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        for cost in (0.0, -1.0, math.nan):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                bucket.request(0.0, cost=cost)
        with self.subTest("above capacity"), self.assertRaises(ValueError):
            bucket.request(0.0, cost=2.5)

    def test_rejected_cost_does_not_advance_clock(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            bucket.request(5.0, cost=0.0)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, 2.0, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, 1.0)  # type: ignore[arg-type]

    def test_sliding_window_rejects_bad_window(self) -> None:
        for window in (0.0, -1.0, math.nan, math.inf, False):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(1, window)

    def test_simulators_validate_parameters(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket([0.0], rate=0.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket([], rate=1.0, capacity=-1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([0.0], limit=0, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window([], limit=1, window_s=0.0)


if __name__ == "__main__":
    unittest.main()
