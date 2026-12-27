import math
import unittest

from repo_ready.rate_limit_sim_d27o10c_250 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)
        self.assertEqual(decisions[0].remaining, 4.0)

    def test_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10)
        self.assertTrue(bucket.request(0.0, cost=4).allowed)
        self.assertTrue(bucket.request(0.0, cost=6).allowed)
        denied = bucket.request(0.0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_idle_time_never_exceeds_capacity(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        for _ in range(3):
            bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)


class TestTokenBucketRefill(unittest.TestCase):
    def test_partial_refill_is_precise(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=2)
        bucket.request(0.0)
        bucket.request(0.0)
        self.assertFalse(bucket.request(0.25).allowed)  # only 0.5 tokens
        decision = bucket.request(0.5)  # 1.0 token accumulated
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.0, places=9)

    def test_refill_accumulates_across_denials(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.1).allowed)  # 0.4 tokens
        self.assertFalse(bucket.request(0.2).allowed)  # 0.8 tokens
        self.assertTrue(bucket.request(0.25).allowed)  # 1.0 token

    def test_fractional_rate_refill(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=1)
        bucket.request(0.0)
        self.assertFalse(bucket.request(1.9).allowed)
        self.assertTrue(bucket.request(2.0).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_for_empty_bucket(self) -> None:
        bucket = TokenBucket(rate=4.0, capacity=1)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.25)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=4)
        bucket.request(0.0, cost=4)
        decision = bucket.request(0.5, cost=2)  # 1 token available
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 0.5)

    def test_request_succeeds_at_retry_time(self) -> None:
        bucket = TokenBucket(rate=3.0, capacity=1)
        bucket.request(0.0)
        denied = bucket.request(0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(0.1 + denied.retry_after_s).allowed)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)

    def test_cost_above_capacity_is_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            bucket.request(0.0, cost=3)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [window.request(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[2].remaining, 0.0)
        self.assertEqual(decisions[0].remaining, 2.0)

    def test_window_boundary_is_half_open(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(9.999).allowed)
        self.assertTrue(window.request(10.0).allowed)

    def test_retry_after_is_time_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=10.0)
        for t in (0.0, 1.0, 2.0):
            self.assertTrue(window.request(t).allowed)
        denied = window.request(3.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 7.0)
        self.assertTrue(window.request(3.0 + denied.retry_after_s).allowed)

    def test_denied_requests_are_not_recorded(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertFalse(window.request(1.0).allowed)
        self.assertFalse(window.request(2.0).allowed)
        self.assertTrue(window.request(5.0).allowed)

    def test_sliding_window_frees_slots_gradually(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=4.0)
        self.assertTrue(window.request(0.0).allowed)
        self.assertTrue(window.request(2.0).allowed)
        self.assertFalse(window.request(3.0).allowed)
        self.assertTrue(window.request(4.0).allowed)  # t=0 expired
        self.assertFalse(window.request(5.0).allowed)
        self.assertAlmostEqual(window.request(5.5).retry_after_s, 0.5)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        result = simulate_trace(bucket, [0.0, 0.0, 0.0, 0.5, 5.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, False, True],
        )
        stats = result.stats
        self.assertEqual(stats.total, 5)
        self.assertEqual(stats.allowed, 3)
        self.assertEqual(stats.rejected, 2)
        self.assertAlmostEqual(stats.rejection_rate, 0.4)
        self.assertAlmostEqual(stats.max_retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[2].retry_after_s, 1.0)
        self.assertAlmostEqual(result.decisions[3].retry_after_s, 0.5)

    def test_window_trace_returns_decisions_with_timestamps(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate_trace(window, [0, 1, 2, 11])
        self.assertEqual([d.timestamp for d in result.decisions], [0.0, 1.0, 2.0, 11.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.stats.rejected, 1)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_no_rejections_gives_zero_max_retry(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=5), [0.0, 1.0])
        self.assertEqual(result.stats.rejected, 0)
        self.assertEqual(result.stats.max_retry_after_s, 0.0)

    def test_non_monotonic_trace_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 2.0, 1.0])
        # Nothing was processed, so the bucket is still full.
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(0.0).allowed)

    def test_trace_earlier_than_limiter_clock_rejected(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        window.request(10.0)
        with self.assertRaises(ValueError):
            simulate_trace(window, [10.5, 9.0])
        self.assertTrue(window.request(10.5).allowed)

    def test_invalid_timestamp_in_trace_rejected(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        for bad in (math.nan, math.inf, -math.inf, "1.0", None, True):
            with self.assertRaises(ValueError):
                simulate_trace(window, [0.0, bad])


class TestMonotonicTimestamps(unittest.TestCase):
    def test_equal_timestamps_are_allowed(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.request(3.0)
        self.assertFalse(bucket.request(3.0).allowed)

    def test_decreasing_timestamp_raises_token_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        bucket.request(3.0)
        with self.assertRaises(ValueError):
            bucket.request(2.0)

    def test_decreasing_timestamp_raises_window(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(3.0)
        with self.assertRaises(ValueError):
            window.request(2.0)

    def test_non_finite_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                bucket.request(bad)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rate_must_be_positive_finite(self) -> None:
        for bad in (0, 0.0, -1.0, math.nan, math.inf, "2", None, True):
            with self.subTest(rate=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1)

    def test_token_bucket_capacity_must_be_positive_finite(self) -> None:
        for bad in (0, -3, math.nan, math.inf, "5", None, False):
            with self.subTest(capacity=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=bad)

    def test_token_bucket_cost_must_be_positive_finite(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        for bad in (0, -1, math.nan, math.inf, "1", None):
            with self.subTest(cost=bad):
                with self.assertRaises(ValueError):
                    bucket.request(0.0, cost=bad)

    def test_window_limit_must_be_positive_int(self) -> None:
        for bad in (0, -1, 1.5, 2.0, True, "3", None):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)

    def test_window_size_must_be_positive_finite(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, "1", None, True):
            with self.subTest(window_s=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_valid_int_parameters_are_accepted(self) -> None:
        bucket = TokenBucket(rate=2, capacity=4)
        self.assertEqual(bucket.request(0).remaining, 3.0)
        window = SlidingWindowCounter(limit=2, window_s=5)
        self.assertTrue(window.request(0).allowed)


if __name__ == "__main__":
    unittest.main()
