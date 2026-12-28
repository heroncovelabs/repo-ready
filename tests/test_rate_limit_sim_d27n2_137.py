import math
import unittest

from repo_ready.rate_limit_sim_d27n2_137 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_capacity_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.allow(0.0) for _ in range(5)]
        self.assertTrue(all(d.allowed for d in decisions))
        self.assertFalse(bucket.allow(0.0).allowed)

    def test_burst_then_steady_trace_stats(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3.0)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
        result = simulate(bucket, trace)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, True, False])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)

    def test_sliding_window_absorbs_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        decisions = [window.allow(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t += 0.1
        decision = bucket.allow(t)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.retry_after_s, 0.0)

    def test_refill_at_rate_point_three_short_of_one_token_is_denied(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.allow(0.0)
        self.assertFalse(bucket.allow(3.0).allowed)  # only 0.9 tokens refilled

    def test_refill_at_rate_point_three_reaches_one_token_after_ten_thirds(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1.0)
        bucket.allow(0.0)
        self.assertTrue(bucket.allow(10 / 3).allowed)

    def test_refill_at_rate_one_point_one_is_exact(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        bucket.allow(0.0)
        self.assertTrue(bucket.allow(1 / 1.1).allowed)

    def test_tokens_never_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=2.0)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_large_timestamps_do_not_lose_refill(self) -> None:
        base = 1e12
        bucket = TokenBucket(rate=0.3, capacity=1.0, start_time=base)
        self.assertTrue(bucket.allow(base).allowed)
        denied = bucket.allow(base)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(base + denied.retry_after_s).allowed)

    def test_sliding_window_refill_at_large_timestamps(self) -> None:
        base = 1e12
        window = SlidingWindowCounter(limit=1, window_s=0.3, start_time=base)
        self.assertTrue(window.allow(base).allowed)
        denied = window.allow(base + 0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(window.allow(base + 0.1 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_bucket_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_bucket_retry_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=2.0)
        bucket.allow(0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)

    def test_bucket_admits_at_exactly_retry_after_for_varied_rates(self) -> None:
        for rate in (0.3, 1.1, 0.1, 7.0, 2.5):
            for base in (0.0, 1e9, 1e12):
                with self.subTest(rate=rate, base=base):
                    bucket = TokenBucket(rate=rate, capacity=1.0, start_time=base)
                    bucket.allow(base)
                    denied = bucket.allow(base)
                    self.assertFalse(denied.allowed)
                    self.assertTrue(bucket.allow(base + denied.retry_after_s).allowed)

    def test_bucket_denial_retry_is_not_zero_after_partial_refill(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_window_retry_points_at_next_admissible_time(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            self.assertTrue(window.allow(t).allowed)
        denied = window.allow(0.3)
        self.assertFalse(denied.allowed)
        # previous window holds 3, weight at t=1.0 is 1 -> need 1/3 s more
        self.assertAlmostEqual(denied.retry_after_s, 1.0 + 1 / 3 - 0.3)
        self.assertTrue(window.allow(0.3 + denied.retry_after_s).allowed)

    def test_window_retry_is_positive_when_denied(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=2.0)
        window.allow(0.0)
        denied = window.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.allow(denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)


class TestRemainingAndStats(unittest.TestCase):
    def test_remaining_tokens_track_burst(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        remaining = [bucket.allow(0.0).remaining for _ in range(4)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0, 0.0])

    def test_window_remaining_counts_down(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        remaining = [window.allow(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_simulation_decisions_carry_timestamps(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1.0), [0.0, 0.5, 1.0])
        self.assertEqual([d.timestamp for d in result.decisions], [0.0, 0.5, 1.0])
        self.assertEqual(result.stats.allowed, 2)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0, 0.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_request(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_token_bucket_rejects_bool_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1.0)

    def test_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_fractional_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.5, window_s=1.0)

    def test_window_rejects_non_positive_window(self) -> None:
        for window_s in (0, -1.0, math.inf):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            bucket.allow(math.nan)
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [0.0, math.inf])

    def test_decreasing_timestamp_rejected_by_limiter(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.allow(5.0)
        with self.assertRaises(ValueError):
            window.allow(4.0)

    def test_decreasing_trace_rejected_before_state_changes(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.allow(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
