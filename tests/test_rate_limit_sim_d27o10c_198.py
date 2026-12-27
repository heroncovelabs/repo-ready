import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_198 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TokenBucketBurstTests(unittest.TestCase):
    def test_full_burst_absorbed_then_denied(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=5)
        results = [tb.offer(0.0).allowed for _ in range(7)]
        self.assertEqual(results, [True] * 5 + [False, False])

    def test_burst_refills_only_after_time_passes(self) -> None:
        tb = TokenBucket(rate=2.0, capacity=3)
        for _ in range(3):
            self.assertTrue(tb.offer(0.0).allowed)
        self.assertFalse(tb.offer(0.0).allowed)
        self.assertTrue(tb.offer(0.5).allowed)  # 0.5s * 2/s = 1 token

    def test_refill_capped_at_capacity(self) -> None:
        tb = TokenBucket(rate=10.0, capacity=2)
        tb.offer(0.0)
        d = tb.offer(1000.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 1.0)

    def test_weighted_cost(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=4)
        self.assertTrue(tb.offer(0.0, cost=3).allowed)
        d = tb.offer(0.0, cost=2)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 1.0)


class RefillPrecisionTests(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=10, start_s=0.0)
        for _ in range(10):
            self.assertTrue(tb.offer(0.0).allowed)
        steps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        balances = [tb.offer(t, cost=10).remaining for t in steps]
        # Each 0.1s refill adds exactly 0.1 token; ten of them give exactly one.
        self.assertEqual(balances, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        self.assertTrue(tb.offer(1.0).allowed)  # exactly one whole token

    def test_point_one_steps_exact_at_rate_one(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=1, start_s=0.0)
        self.assertTrue(tb.offer(0.0).allowed)
        ts = [0.1 * k for k in range(1, 11)]
        admitted = [tb.offer(t).allowed for t in ts[:-1]]
        self.assertEqual(admitted, [False] * 9)
        self.assertTrue(tb.offer(ts[-1]).allowed)

    def test_rate_point_three_exact_admission(self) -> None:
        tb = TokenBucket(rate=0.3, capacity=1)
        self.assertTrue(tb.offer(0.0).allowed)
        d = tb.offer(1.0)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.offer(1.0 + d.retry_after_s).allowed)

    def test_large_timestamp_precision(self) -> None:
        base = 1.7e9
        tb = TokenBucket(rate=0.3, capacity=1, start_s=base)
        self.assertTrue(tb.offer(base).allowed)
        d = tb.offer(base + 0.5)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(tb.offer(base + 0.5 + d.retry_after_s).allowed)

    def test_rate_one_point_one_retry_admits(self) -> None:
        tb = TokenBucket(rate=1.1, capacity=1)
        tb.offer(0.0)
        d = tb.offer(0.0)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.offer(d.retry_after_s).allowed)


class RetryAfterTests(unittest.TestCase):
    def test_denied_never_zero_retry(self) -> None:
        tb = TokenBucket(rate=1000.0, capacity=1)
        tb.offer(5.0)
        d = tb.offer(5.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_retry_after_is_time_to_next_token(self) -> None:
        tb = TokenBucket(rate=4.0, capacity=1)
        tb.offer(0.0)
        d = tb.offer(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.15, places=12)

    def test_allowed_has_zero_retry(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        self.assertEqual(tb.offer(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_admits(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            self.assertTrue(sw.offer(t).allowed)
        d = sw.offer(0.3)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(sw.offer(0.3 + d.retry_after_s).allowed)

    def test_sliding_window_denied_never_zero_retry(self) -> None:
        sw = SlidingWindowCounter(limit=1, window_s=0.3)
        self.assertTrue(sw.offer(1.1).allowed)
        d = sw.offer(1.1)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(sw.offer(1.1 + d.retry_after_s).allowed)


class SlidingWindowTests(unittest.TestCase):
    def test_previous_window_weighted_overlap(self) -> None:
        sw = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in (0.1, 0.2, 0.3, 0.4):
            self.assertTrue(sw.offer(t).allowed)
        # Window 1 starts at 1.0; prev=4 weighted by (1 - 0.5) = 2 at t=1.5.
        self.assertTrue(sw.offer(1.5).allowed)  # est 2 + 1 <= 4
        self.assertTrue(sw.offer(1.5).allowed)  # est 2 + 2 <= 4
        self.assertFalse(sw.offer(1.5).allowed)  # est 2 + 3 > 4

    def test_full_window_recovery(self) -> None:
        sw = SlidingWindowCounter(limit=2, window_s=1.0)
        sw.offer(0.0)
        sw.offer(0.0)
        self.assertFalse(sw.offer(0.5).allowed)
        self.assertTrue(sw.offer(2.0).allowed)

    def test_remaining_reported(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=1.0)
        self.assertEqual(sw.offer(0.0).remaining, 2.0)
        self.assertEqual(sw.offer(0.0).remaining, 1.0)


class SimulateTraceTests(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        res = simulate_trace(tb, [0.0, 0.0, 0.0, 0.5, 0.5, 3.0])
        allowed = [d.allowed for d in res.decisions]
        self.assertEqual(allowed, [True, True, False, False, False, True])
        self.assertEqual(res.stats.total, 6)
        self.assertEqual(res.stats.allowed, 3)
        self.assertEqual(res.stats.rejected, 3)
        self.assertAlmostEqual(res.stats.rejection_rate, 0.5)
        self.assertGreater(res.stats.max_retry_after_s, 0.0)
        self.assertGreater(res.decisions[2].retry_after_s, 0.0)

    def test_empty_trace(self) -> None:
        res = simulate_trace(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(res.stats.total, 0)
        self.assertEqual(res.stats.rejection_rate, 0.0)
        self.assertEqual(res.decisions, ())

    def test_remaining_tokens_per_request(self) -> None:
        res = simulate_trace(TokenBucket(rate=1.0, capacity=3), [0.0, 0.0])
        self.assertEqual([d.remaining for d in res.decisions], [2.0, 1.0])


class InvalidInputTests(unittest.TestCase):
    def test_non_positive_rate_rejected(self) -> None:
        for bad in (0, 0.0, -1.0):
            with self.subTest(rate=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1)

    def test_non_finite_rate_rejected(self) -> None:
        for bad in (math.nan, math.inf):
            with self.subTest(rate=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1)

    def test_non_positive_capacity_rejected(self) -> None:
        for bad in (0, -2.5):
            with self.subTest(capacity=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=bad)

    def test_bool_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)

    def test_sliding_window_invalid_limit_and_window(self) -> None:
        for bad in (0, -1, 1.5):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
        for bad in (0.0, -1.0, math.nan):
            with self.subTest(window=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_cost_above_capacity_rejected(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            tb.offer(0.0, cost=3)
        with self.assertRaises(ValueError):
            tb.offer(0.0, cost=0)

    def test_non_monotonic_offer_rejected(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        tb.offer(5.0)
        with self.assertRaises(ValueError):
            tb.offer(4.0)
        sw = SlidingWindowCounter(limit=2, window_s=1.0)
        sw.offer(5.0)
        with self.assertRaises(ValueError):
            sw.offer(4.9)

    def test_non_monotonic_trace_rejected_before_running(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate_trace(tb, [0.0, 2.0, 1.0])
        self.assertEqual(tb.tokens, 2.0)  # limiter untouched

    def test_non_finite_timestamp_rejected(self) -> None:
        tb = TokenBucket(rate=1.0, capacity=2)
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(t=bad):
                with self.assertRaises(ValueError):
                    tb.offer(bad)
        with self.assertRaises(ValueError):
            simulate_trace(tb, [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
