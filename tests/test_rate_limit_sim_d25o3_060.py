import math
import unittest

from repo_ready.rate_limit_sim_d25o3_060 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        # Ten 0.1-token refills sum to 0.9999999999999999 in floats; the
        # tenth must still yield a whole token.
        result = simulate(bucket, [float(t) for t in range(11)])
        self.assertEqual([d.allowed for d in result.decisions], [False] * 10 + [True])
        self.assertAlmostEqual(result.decisions[5].remaining, 0.5)
        self.assertAlmostEqual(result.decisions[9].retry_after_s, 1.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        bucket.request(0.0)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.2)
        self.assertAlmostEqual(denied.retry_after_s, 0.4)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_with_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=4, initial_tokens=1)
        denied = bucket.request(0.0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.rejected, 1)

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            self.assertTrue(limiter.request(5.0).allowed)
        # At t=12.5 the previous window still overlaps 75%: estimate is 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Estimate 4 must decay to 3, i.e. 25% into the new window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(1.0)
        limiter.request(1.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # The current count (2) must decay to 1 as the next window's previous.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_counts_reset_after_two_idle_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertTrue(limiter.request(2.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_max_retry_after_aggregate(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [0.0, 0.0, 0.5])
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_is_deterministic(self) -> None:
        trace = [0.0, 0.0, 0.2, 0.3, 1.7, 1.7, 1.7, 4.0]
        first = simulate(SlidingWindowCounter(2, 1.0), trace)
        second = simulate(SlidingWindowCounter(2, 1.0), trace)
        self.assertEqual(first, second)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(1.0, 2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        self.assertEqual(bucket.tokens, 2.0)


class TestValidation(unittest.TestCase):
    def test_invalid_token_bucket_parameters(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)

    def test_invalid_initial_tokens(self) -> None:
        for initial in (-1, 3, "1"):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1.0, 2, initial_tokens=initial)  # type: ignore[arg-type]

    def test_invalid_sliding_window_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -1.0), ("3", 1)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)  # type: ignore[arg-type]

    def test_invalid_costs(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            for cost in (0, -1, 3, math.nan):
                with self.subTest(limiter=type(limiter).__name__, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.request(0.0, cost=cost)

    def test_decreasing_timestamp_rejected_by_limiters(self) -> None:
        for limiter in (TokenBucket(1.0, 2), SlidingWindowCounter(2, 1.0)):
            limiter.request(5.0)
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.request(4.9)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), [0.0, bad])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
