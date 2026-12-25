import math
import unittest

from repo_ready.rate_limit_sim_d25o4_048 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.request(0.0, cost=2.0)
        decision = bucket.request(0.15, cost=1.0)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5, places=12)
        # Many tiny refill steps accumulate to one token without drifting early.
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.request(0.0)
        for step in range(1, 1000):
            self.assertFalse(bucket.request(step / 1000).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.request(0.0, cost=3.0)
        bucket.request(100.0, cost=1.0)
        self.assertEqual(bucket.tokens, 2.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0)
        bucket.request(0.0, cost=4.0)
        decision = bucket.request(0.25, cost=3.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)
        self.assertAlmostEqual(decision.retry_after_s, 1.25)
        self.assertTrue(bucket.request(0.25 + decision.retry_after_s, cost=3.0).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        decision = TokenBucket(rate_per_s=1.0, capacity=1.0).request(0.0)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_invalid_parameters(self) -> None:
        for rate, capacity in [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0),
                               (math.nan, 1.0), (1.0, math.inf), (True, 1.0), ("1", 1.0)]:
            with self.subTest(rate=rate, capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate, capacity)

    def test_invalid_requests(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)
        with self.assertRaises(ValueError):
            bucket.request(6.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.request(6.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.request(math.nan)
        self.assertEqual(bucket.tokens, 1.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        result = simulate(SlidingWindowCounter(limit=3.0, window_s=10.0), [1.0, 1.0, 2.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(result.stats.rejected, 1)

    def test_previous_window_weighted(self) -> None:
        counter = SlidingWindowCounter(limit=4.0, window_s=10.0)
        for _ in range(4):
            counter.request(5.0)
        # At t=12.5, 75% of the previous window overlaps: 4 * 0.75 = 3 used.
        decision = counter.request(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0)
        self.assertFalse(counter.request(12.5).allowed)

    def test_retry_after_within_window(self) -> None:
        counter = SlidingWindowCounter(limit=4.0, window_s=10.0)
        for _ in range(4):
            counter.request(5.0)
        decision = counter.request(11.0, cost=2.0)
        self.assertFalse(decision.allowed)
        # Need 4 * (1 - t / 10) <= 2, i.e. t >= 5 into the window.
        self.assertAlmostEqual(decision.retry_after_s, 4.0)
        self.assertFalse(counter.request(14.9, cost=2.0).allowed)
        self.assertTrue(counter.request(15.0, cost=2.0).allowed)

    def test_retry_after_spans_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=2.0, window_s=10.0)
        counter.request(8.0, cost=2.0)
        decision = counter.request(9.0)
        self.assertFalse(decision.allowed)
        # Wait 1s to reach t=10, then 2 * (1 - t / 10) <= 1 needs t >= 5.
        self.assertAlmostEqual(decision.retry_after_s, 6.0)
        self.assertTrue(counter.request(9.0 + decision.retry_after_s).allowed)

    def test_long_gap_resets_counts(self) -> None:
        counter = SlidingWindowCounter(limit=1.0, window_s=1.0)
        counter.request(0.0)
        self.assertTrue(counter.request(5.0).allowed)

    def test_invalid_parameters(self) -> None:
        for limit, window in [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (1.0, math.nan)]:
            with self.subTest(limit=limit, window=window):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit, window)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2.0, 1.0).request(0.0, cost=3.0)


class TestSimulate(unittest.TestCase):
    def test_trace_with_costs_and_stats(self) -> None:
        trace = [(0.0, 2.0), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0)]
        result = simulate(TokenBucket(rate_per_s=2.0, capacity=3.0), trace)
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, True])
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_max_retry_after(self) -> None:
        result = simulate(TokenBucket(rate_per_s=0.5, capacity=1.0), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(result.stats.max_retry_after_s, 2.0)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_non_monotonic_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertEqual(bucket.tokens, 2.0)

    def test_invalid_trace_items(self) -> None:
        for trace in ([(0.0,)], [(0.0, -1.0)], [math.inf], ["0"], [(0.0, 5.0)]):
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), trace)

    def test_trace_before_limiter_state_rejected(self) -> None:
        counter = SlidingWindowCounter(limit=2.0, window_s=1.0)
        counter.request(3.0)
        with self.assertRaises(ValueError):
            simulate(counter, [1.0])


if __name__ == "__main__":
    unittest.main()
