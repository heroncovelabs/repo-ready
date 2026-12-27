import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_110 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_full_capacity_burst(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [tb.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_token_bucket_refills_after_burst(self) -> None:
        tb = TokenBucket(rate_per_s=2.0, capacity=2)
        tb.try_acquire(0.0)
        tb.try_acquire(0.0)
        self.assertFalse(tb.try_acquire(0.0).allowed)
        self.assertTrue(tb.try_acquire(0.5).allowed)

    def test_token_bucket_refill_capped_at_capacity(self) -> None:
        tb = TokenBucket(rate_per_s=10.0, capacity=3)
        tb.try_acquire(0.0)
        # A long idle period must not accumulate beyond capacity.
        d = tb.try_acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 2.0)

    def test_sliding_window_admits_limit_then_denies(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=1.0)
        allowed = [sw.try_acquire(0.1 * i).allowed for i in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_sliding_window_counts_previous_window_share(self) -> None:
        sw = SlidingWindowCounter(limit=4, window_s=1.0)
        for ts in (0.1, 0.2, 0.3, 0.4):
            self.assertTrue(sw.try_acquire(ts).allowed)
        # At t=1.5 the previous window contributes 4 * 0.5 = 2, leaving room for 2.
        self.assertTrue(sw.try_acquire(1.5).allowed)
        self.assertTrue(sw.try_acquire(1.5).allowed)
        self.assertFalse(sw.try_acquire(1.5).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        tb = TokenBucket(rate_per_s=0.1, capacity=5, initial_tokens=0)
        self.assertFalse(tb.try_acquire(0.0).allowed)
        # Ten refills of 0.1 tokens each add up to exactly one token.
        d = tb.try_acquire(10.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0.0)

    def test_ten_float_steps_refill_exactly_one_token(self) -> None:
        tb = TokenBucket(rate_per_s=0.1, capacity=1, initial_tokens=0)
        self.assertFalse(tb.try_acquire(0.0).allowed)
        allowed = [tb.try_acquire(float(i)).allowed for i in range(1, 11)]
        self.assertEqual(allowed.count(True), 1)
        self.assertTrue(allowed[-1])

    def test_request_at_retry_after_is_admitted_for_rate_point_three(self) -> None:
        tb = TokenBucket(rate_per_s=0.3, capacity=1, initial_tokens=0)
        d = tb.try_acquire(0.7)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_acquire(0.7 + d.retry_after_s).allowed)

    def test_request_at_retry_after_is_admitted_for_rate_point_one_one(self) -> None:
        tb = TokenBucket(rate_per_s=1.1, capacity=1, initial_tokens=0)
        d = tb.try_acquire(3.3)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_acquire(3.3 + d.retry_after_s).allowed)

    def test_request_at_retry_after_admitted_at_large_timestamp(self) -> None:
        base = 1_700_000_000.3
        tb = TokenBucket(rate_per_s=0.3, capacity=1)
        self.assertTrue(tb.try_acquire(base).allowed)
        d = tb.try_acquire(base + 0.1)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_acquire(base + 0.1 + d.retry_after_s).allowed)

    def test_sliding_window_retry_admitted_at_exact_boundary(self) -> None:
        sw = SlidingWindowCounter(limit=3, window_s=1.0)
        for ts in (0.1, 0.2, 0.3):
            self.assertTrue(sw.try_acquire(ts).allowed)
        d = sw.try_acquire(0.4)
        self.assertFalse(d.allowed)
        self.assertTrue(sw.try_acquire(0.4 + d.retry_after_s).allowed)

    def test_sliding_window_retry_admitted_at_large_timestamp(self) -> None:
        base = 1_000_000_000.7
        sw = SlidingWindowCounter(limit=2, window_s=0.3)
        self.assertTrue(sw.try_acquire(base).allowed)
        self.assertTrue(sw.try_acquire(base).allowed)
        d = sw.try_acquire(base + 0.01)
        self.assertFalse(d.allowed)
        self.assertTrue(sw.try_acquire(base + 0.01 + d.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_zero_wait(self) -> None:
        tb = TokenBucket(rate_per_s=5.0, capacity=1, initial_tokens=0)
        d = tb.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_token_bucket_retry_after_matches_deficit(self) -> None:
        tb = TokenBucket(rate_per_s=4.0, capacity=2, initial_tokens=0.5)
        d = tb.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.125, places=12)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=1)
        d = tb.try_acquire(0.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_sliding_window_retry_after_is_positive_and_finite(self) -> None:
        sw = SlidingWindowCounter(limit=1, window_s=2.0)
        self.assertTrue(sw.try_acquire(0.5).allowed)
        d = sw.try_acquire(0.5)
        self.assertFalse(d.allowed)
        self.assertTrue(math.isfinite(d.retry_after_s))
        self.assertGreater(d.retry_after_s, 0.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_reports_decisions_and_stats(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=2)
        result = simulate(tb, [0.0, 0.0, 0.0, 0.5, 0.5, 3.0])
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 6)
        self.assertEqual(len(result.decisions), 6)
        self.assertFalse(result.decisions[2].allowed)
        self.assertGreater(result.decisions[2].retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual((result.total, result.rejected, result.rejection_rate), (0, 0, 0.0))


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0, float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for cap in (0, -2.0, float("nan")):
            with self.subTest(capacity=cap), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=cap)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_token_bucket_rejects_initial_tokens_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=3)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=2, initial_tokens=-0.1)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 2.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0, -1.0, float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_timestamp_rejected(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=1)
        sw = SlidingWindowCounter(limit=1, window_s=1.0)
        for ts in (float("nan"), float("inf"), "0.1", None):
            with self.subTest(ts=ts):
                with self.assertRaises(ValueError):
                    tb.try_acquire(ts)
                with self.assertRaises(ValueError):
                    sw.try_acquire(ts)


class TestMonotonicTrace(unittest.TestCase):
    def test_limiter_rejects_backwards_timestamp_without_state_change(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertTrue(tb.try_acquire(5.0).allowed)
        with self.assertRaises(ValueError):
            tb.try_acquire(4.0)
        self.assertFalse(tb.try_acquire(5.0).allowed)

    def test_sliding_window_rejects_backwards_timestamp(self) -> None:
        sw = SlidingWindowCounter(limit=5, window_s=1.0)
        sw.try_acquire(2.0)
        with self.assertRaises(ValueError):
            sw.try_acquire(1.0)

    def test_simulate_rejects_non_monotonic_trace(self) -> None:
        tb = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(tb, [0.0, 2.0, 1.0])
        self.assertEqual(tb.try_acquire(2.0).remaining, 4.0)

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=5), [0.0, math.nan])


if __name__ == "__main__":
    unittest.main()
