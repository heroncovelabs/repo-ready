import math
import unittest

from repo_ready.rate_limit_sim_d27o9a_087 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_starts_full_and_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, start=0.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_denied_burst_reports_remaining_zero(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_bucket_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=3)
        bucket.request(0.0)
        self.assertEqual(bucket.tokens_at(1000.0), 3.0)

    def test_window_absorbs_up_to_limit_within_one_window(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        results = [window.request(1.0).allowed for _ in range(5)]
        self.assertEqual(results, [True] * 4 + [False])

    def test_window_previous_window_weighs_into_estimate(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(window.request(5.0).allowed)
        # Just after the boundary, the previous window still weighs ~1.0.
        self.assertFalse(window.request(10.5).allowed)
        self.assertAlmostEqual(window.estimate_at(10.5), 9.5)

    def test_window_previous_weight_decays_to_zero(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            window.request(5.0)
        self.assertEqual(window.estimate_at(20.0), 0.0)
        self.assertTrue(window.request(20.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        # Rate 1 token per 0.1 s: each 0.1 s refill yields exactly one token.
        bucket = TokenBucket(rate=10.0, capacity=10, start=0.0)
        for _ in range(10):
            self.assertTrue(bucket.request(0.0).allowed)  # drain the full bucket
        for step in range(1, 11):
            now = step / 10.0
            self.assertEqual(bucket.tokens_at(now), 1.0)
            self.assertTrue(bucket.request(now).allowed)
            self.assertEqual(bucket.tokens_at(now), 0.0)

    def test_rate_point_three_refill_exact_at_large_timestamp(self) -> None:
        base = 1_700_000_000.0
        bucket = TokenBucket(rate=0.3, capacity=1, start=base)
        self.assertTrue(bucket.request(base).allowed)
        self.assertFalse(bucket.request(base).allowed)
        # One token takes 1/0.3 s; the float timestamp base + 10/3 is admitted.
        denied = bucket.request(base + 1.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 10.0 / 3.0 - 1.0, places=6)
        self.assertTrue(bucket.request(base + 1.0 + denied.retry_after_s).allowed)

    def test_rate_point_one_ten_refills_admit_one_request(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1, start=0.0)
        bucket.request(0.0)
        t = 0.0
        for _ in range(10):
            t += 1.0
        self.assertTrue(bucket.request(t).allowed)

    def test_sliding_window_rate_point_three_overlap_is_exact(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.1)
        for _ in range(3):
            window.request(0.0)
        self.assertEqual(window.estimate_at(1.1), 3.0)


class TestRetryAfter(unittest.TestCase):
    def assert_admitted_after_retry(self, limiter, now: float, retry: float) -> None:
        self.assertGreater(retry, 0.0)
        self.assertTrue(limiter.request(now + retry).allowed)

    def test_denied_bucket_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, start=0.0)
        bucket.request(0.0)
        denied = bucket.request(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_bucket_admitted_exactly_after_retry_for_rates(self) -> None:
        for rate in (0.3, 1.1, 0.1, 7.0):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate=rate, capacity=1, start=0.0)
                bucket.request(0.0)
                denied = bucket.request(0.0)
                self.assertFalse(denied.allowed)
                self.assertTrue(bucket.request(denied.retry_after_s).allowed)

    def test_bucket_admitted_exactly_after_retry_at_large_timestamp(self) -> None:
        for rate in (0.3, 1.1):
            with self.subTest(rate=rate):
                base = 1_700_000_000.123
                bucket = TokenBucket(rate=rate, capacity=2, start=base)
                bucket.request(base)
                bucket.request(base)
                denied = bucket.request(base + 0.01)
                self.assertFalse(denied.allowed)
                self.assertTrue(bucket.request(base + 0.01 + denied.retry_after_s).allowed)

    def test_bucket_retry_value_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1, start=0.0)
        bucket.request(0.0)
        denied = bucket.request(0.25)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)

    def test_window_admitted_exactly_after_retry(self) -> None:
        for limit, window_s in ((3, 1.1), (5, 0.3), (2, 10.0)):
            with self.subTest(limit=limit, window_s=window_s):
                window = SlidingWindowCounter(limit=limit, window_s=window_s)
                for _ in range(limit):
                    window.request(0.0)
                denied = window.request(0.0)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(window.request(denied.retry_after_s).allowed)

    def test_window_admitted_exactly_after_retry_at_large_timestamp(self) -> None:
        base = 1_700_000_000.0
        window = SlidingWindowCounter(limit=3, window_s=1.1, start=base)
        for _ in range(3):
            window.request(base)
        denied = window.request(base + 0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(window.request(base + 0.5 + denied.retry_after_s).allowed)

    def test_window_retry_waits_for_next_window_when_previous_is_full(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.request(0.0)
        window.request(0.0)
        denied = window.request(10.0)  # previous=2 full weight
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.request(10.0 + denied.retry_after_s).allowed)


class TestTraceSimulation(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3, start=0.0)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.0, 0.5, 5.0])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, False, True])
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 6)
        self.assertGreater(result.max_retry_after_s, 0.0)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_trace_with_costs(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=4, start=0.0)
        result = simulate_trace(bucket, [0.0, 0.0], costs=[3.0, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, False])
        self.assertEqual(result.decisions[0].remaining, 1.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual((result.total, result.allowed, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate_trace(window, [0.0, 0.1, 0.2, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.rejected, 1)


class TestValidation(unittest.TestCase):
    def test_bucket_rejects_non_positive_or_non_finite_rate(self) -> None:
        for rate in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.5, math.nan, math.inf, None):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_bucket_rejects_non_finite_start(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start=math.nan)

    def test_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_non_positive_window(self) -> None:
        for window_s in (0, -1.0, math.inf):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_monotonic_bucket_trace_fails_closed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_non_monotonic_window_trace_fails_closed(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(5.0)
        with self.assertRaises(ValueError):
            window.request(4.9)

    def test_simulate_rejects_unsorted_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5), [0.0, 2.0, 1.0])

    def test_simulate_rejects_non_finite_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5), [0.0, math.nan])

    def test_simulate_rejects_mismatched_costs(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5), [0.0, 1.0], costs=[1.0])

    def test_non_positive_or_oversized_cost_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=0)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            window.request(0.0, cost=-1)
        with self.assertRaises(ValueError):
            window.request(0.0, cost=5)


if __name__ == "__main__":
    unittest.main()
