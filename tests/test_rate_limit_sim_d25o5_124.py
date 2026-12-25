import math
import unittest

from repo_ready.rate_limit_sim_d25o5_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual((result.total, result.allowed, result.rejected), (7, 5, 2))
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        timestamps = [0.0] + [i * 1.0 for i in range(1, 10)]
        for t in timestamps:
            self.assertFalse(bucket.request(t).allowed)
        decision = bucket.request(10.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.request(0.0, cost=3)
        decision = bucket.request(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_is_time_to_refill_deficit(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=2)
        bucket.request(0.0, cost=2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertAlmostEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.125 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        self.assertEqual(TokenBucket(1.0, 1).request(0.0).retry_after_s, 0.0)

    def test_invalid_parameters_rejected(self) -> None:
        for rate, capacity in [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1), ("1", 1)]:
            with self.subTest(rate=rate, capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate, capacity)
        for initial in (-1, 5, math.nan):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(1.0, 2, initial_tokens=initial)

    def test_invalid_requests_fail_closed(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        for timestamp, cost in [(4.0, 1), (math.nan, 1), (6.0, 0), (6.0, 3)]:
            with self.subTest(timestamp=timestamp, cost=cost), self.assertRaises(ValueError):
                bucket.request(timestamp, cost)
        self.assertEqual(bucket.request(5.0).remaining, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10.0), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        # At t=12.5 the previous window still counts 75%: 4 * 0.75 = 3.
        decision = limiter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(limiter.request(12.5).allowed)

    def test_retry_after_waits_for_previous_window_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.request(5.0)
        denied = limiter.request(11.0)
        self.assertFalse(denied.allowed)
        # Needs previous weight <= 3/4, i.e. 25% into the window at t=12.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(limiter.request(11.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        limiter.request(0.0)
        limiter.request(0.0)
        denied = limiter.request(4.0)
        # Next window starts at 10; current count 2 must decay to 1 -> t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertFalse(limiter.request(14.9).allowed)
        self.assertTrue(limiter.request(15.0).allowed)

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.request(0.0)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters_rejected(self) -> None:
        for limit, window in [(0, 1.0), (1, 0.0), (-3, 1.0), (1, -1.0), (1, math.nan), (None, 1.0)]:
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit, window)

    def test_invalid_requests_fail_closed(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.request(3.0)
        for timestamp, cost in [(2.0, 1), (math.inf, 1), (3.0, -1), (3.0, 5)]:
            with self.subTest(timestamp=timestamp, cost=cost), self.assertRaises(ValueError):
                limiter.request(timestamp, cost)
        self.assertTrue(limiter.request(3.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_weighted_trace_and_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 4), [(0.0, 3), (0.0, 2), (1.0, 2), 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True, False])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 0.5)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)
        self.assertEqual(result.rejected, 2)
        self.assertEqual(result.rejection_rate, 0.5)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_rejected_before_replay(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_malformed_trace_entries_rejected(self) -> None:
        for trace in ([(0.0,)], [(0.0, 0)], ["soon"]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                simulate(TokenBucket(1.0, 1), trace)


if __name__ == "__main__":
    unittest.main()
