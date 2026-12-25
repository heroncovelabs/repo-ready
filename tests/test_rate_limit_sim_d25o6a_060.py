import math
import unittest

from repo_ready.rate_limit_sim_d25o6a_060 import (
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
        bucket = TokenBucket(rate_per_s=0.1, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        early = bucket.request(9.99)
        self.assertFalse(early.allowed)
        self.assertAlmostEqual(early.remaining, 0.999)
        self.assertTrue(bucket.request(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3, initial_tokens=0)
        self.assertFalse(bucket.request(0.0).allowed)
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

    def test_invalid_parameters(self) -> None:
        invalid = [(0, 1), (-1, 1), (1, 0), (1, -2), (math.nan, 1), (1, math.inf), (True, 1)]
        for rate, capacity in invalid:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)
        with self.assertRaises(ValueError):
            TokenBucket(1.0, 2, initial_tokens=3)

    def test_invalid_request_cost(self) -> None:
        bucket = TokenBucket(1.0, 2)
        for cost in (0, -1, 3):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=cost)

    def test_timestamps_must_not_go_backwards(self) -> None:
        bucket = TokenBucket(1.0, 2)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3, window_s=10), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            self.assertTrue(limiter.request(t).allowed)
        # At t=15 half of the previous window overlaps: estimate is 2.
        decision = limiter.request(15.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (0.0, 1.0, 2.0, 3.0):
            limiter.request(t)
        denied = limiter.request(10.0)
        self.assertFalse(denied.allowed)
        # Previous weight must decay from 4 to 3: a quarter of the window.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(10.0 + denied.retry_after_s).allowed)

    def test_retry_after_spans_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10)
        limiter.request(1.0)
        limiter.request(2.0)
        denied = limiter.request(4.0)
        self.assertFalse(denied.allowed)
        # Next window starts at 10; the count of 2 must decay to 1 by t=15.
        self.assertAlmostEqual(denied.retry_after_s, 11.0)
        self.assertTrue(limiter.request(4.0 + denied.retry_after_s).allowed)

    def test_idle_gap_clears_history(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1)
        self.assertTrue(limiter.request(0.0).allowed)
        self.assertTrue(limiter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0, 1), (1, 0), (-1, 1), (1, -0.5), (math.inf, 1)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2, 1).request(0.0, cost=3)

    def test_timestamps_must_not_go_backwards(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.request(1.0)
        with self.assertRaises(ValueError):
            limiter.request(0.5)


class TestSimulate(unittest.TestCase):
    def test_weighted_trace_and_stats(self) -> None:
        result = simulate(TokenBucket(1.0, 3), [(0.0, 2), (0.0, 2), (1.0, 2)])
        self.assertEqual([d.allowed for d in result.decisions], [True, False, True])
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 1.0)
        self.assertEqual(result.total, 3)
        self.assertAlmostEqual(result.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))

    def test_non_monotonic_trace_rejected_before_applying(self) -> None:
        bucket = TokenBucket(1.0, 1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.request(0.0).allowed)

    def test_malformed_trace_entries(self) -> None:
        for trace in ([math.nan], ["1.0"], [(0.0, 1, 2)], [(0.0, 0)]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(2, 1), trace)


if __name__ == "__main__":
    unittest.main()
