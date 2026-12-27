import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_037 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_full_capacity_burst_then_denies(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=5)
        res = simulate(tb, [0.0] * 7)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 5 + [False] * 2)

    def test_bucket_burst_is_not_allowed_beyond_capacity_after_idle(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=3)
        res = simulate(tb, [0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0])
        self.assertEqual(res.stats.allowed, 6)
        self.assertFalse(res.decisions[3].allowed)
        self.assertFalse(res.decisions[7].allowed)

    def test_sliding_window_absorbs_up_to_limit_in_burst(self):
        sw = SlidingWindowCounter(limit=4, window_s=10.0)
        res = simulate(sw, [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(res.stats.allowed, 4)
        self.assertEqual(res.stats.denied, 1)

    def test_sliding_window_weights_previous_window(self):
        sw = SlidingWindowCounter(limit=10, window_s=10.0)
        res = simulate(sw, [0.0] * 10 + [10.0] * 10)
        # at t=10 the estimate is 10*(1-0) + 0 = 10: nothing admitted
        self.assertEqual(res.stats.allowed, 10)
        # at t=15 the estimate is 10*0.5 = 5, so 5 more are admitted
        res2 = simulate(SlidingWindowCounter(limit=10, window_s=10.0),
                        [0.0] * 10 + [15.0] * 10)
        self.assertEqual(res2.stats.allowed, 15)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_tenth_give_one_token(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=10, start_s=0.0)
        simulate(tb, [0.0] * 10)  # drain
        ts = [round(0.1 * i, 1) for i in range(1, 11)]
        res = simulate(tb, ts)
        self.assertTrue(res.decisions[-1].allowed)
        self.assertFalse(res.decisions[-2].allowed)

    def test_refill_rate_0_3_admits_at_exact_retry(self):
        tb = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(tb.try_request(0.0).allowed)
        d = tb.try_request(0.0)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_request(0.0 + d.retry_after_s).allowed)

    def test_refill_rate_1_1_admits_at_exact_retry(self):
        tb = TokenBucket(rate_per_s=1.1, capacity=2.0)
        tb.try_request(5.0)
        tb.try_request(5.0)
        d = tb.try_request(5.0)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_request(5.0 + d.retry_after_s).allowed)

    def test_large_timestamps_retry_is_admitted(self):
        base = 1.7e9 + 0.123
        tb = TokenBucket(rate_per_s=0.3, capacity=1.0, start_s=base)
        tb.try_request(base)
        d = tb.try_request(base)
        self.assertFalse(d.allowed)
        self.assertTrue(tb.try_request(base + d.retry_after_s).allowed)

    def test_sliding_window_retry_is_admitted_exactly(self):
        for limit, window, t0 in [(3, 1.0, 0.0), (5, 0.7, 1e9 + 0.3), (2, 0.3, 12.1)]:
            sw = SlidingWindowCounter(limit=limit, window_s=window, start_s=t0)
            for _ in range(limit):
                self.assertTrue(sw.try_request(t0).allowed)
            d = sw.try_request(t0)
            self.assertFalse(d.allowed)
            self.assertTrue(sw.try_request(t0 + d.retry_after_s).allowed,
                            msg=f"limit={limit} window={window} t0={t0}")


class TestRetryAfter(unittest.TestCase):
    def test_denied_never_reports_zero(self):
        tb = TokenBucket(rate_per_s=1e12, capacity=1.0)
        tb.try_request(0.0)
        d = tb.try_request(0.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)

    def test_token_bucket_retry_matches_deficit_over_rate(self):
        tb = TokenBucket(rate_per_s=4.0, capacity=1.0)
        tb.try_request(0.0)
        d = tb.try_request(0.0)
        self.assertAlmostEqual(d.retry_after_s, 0.25, places=12)

    def test_token_bucket_partial_refill_shortens_retry(self):
        tb = TokenBucket(rate_per_s=2.0, capacity=1.0)
        tb.try_request(0.0)
        d = tb.try_request(0.25)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25, places=12)

    def test_allowed_request_has_zero_retry(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(tb.try_request(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_positive_and_bounded_by_window(self):
        sw = SlidingWindowCounter(limit=2, window_s=10.0)
        sw.try_request(0.0)
        sw.try_request(0.0)
        d = sw.try_request(0.0)
        self.assertFalse(d.allowed)
        self.assertTrue(0.0 < d.retry_after_s <= 20.0)

    def test_remaining_tokens_reported(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=3.0)
        res = simulate(tb, [0.0, 0.0])
        self.assertAlmostEqual(res.decisions[0].remaining, 2.0)
        self.assertAlmostEqual(res.decisions[1].remaining, 1.0)


class TestTraceStats(unittest.TestCase):
    def test_rejection_stats(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2.0)
        res = simulate(tb, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual((res.stats.total, res.stats.allowed, res.stats.denied), (4, 2, 2))
        self.assertAlmostEqual(res.stats.rejection_rate, 0.5)

    def test_empty_trace(self):
        res = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(res.stats.total, 0)
        self.assertEqual(res.stats.rejection_rate, 0.0)


class TestInvalidParameters(unittest.TestCase):
    def test_non_positive_rate_rejected(self):
        for bad in (0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)

    def test_non_positive_capacity_rejected(self):
        for bad in (0, -2.5):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=bad)

    def test_non_finite_parameters_rejected(self):
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_bool_and_string_parameters_rejected(self):
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1", capacity=1.0)

    def test_sliding_window_invalid_limit_rejected(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)

    def test_sliding_window_non_positive_window_rejected(self):
        for bad in (0.0, -1.0):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_non_monotonic_request_rejected(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1.0)
        tb.try_request(5.0)
        with self.assertRaises(ValueError):
            tb.try_request(4.0)
        sw = SlidingWindowCounter(limit=1, window_s=1.0)
        sw.try_request(5.0)
        with self.assertRaises(ValueError):
            sw.try_request(4.0)

    def test_non_monotonic_trace_rejected_without_mutating_limiter(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate(tb, [0.0, 1.0, 0.5])
        self.assertEqual(tb.tokens, 2.0)

    def test_non_finite_timestamp_rejected(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                tb.try_request(bad)
            with self.assertRaises(ValueError):
                simulate(tb, [bad])

    def test_bool_timestamp_rejected(self):
        tb = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            tb.try_request(True)


if __name__ == "__main__":
    unittest.main()
