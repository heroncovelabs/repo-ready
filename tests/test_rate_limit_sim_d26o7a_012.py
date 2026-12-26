import unittest

from repo_ready.rate_limit_sim_d26o7a_012 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        result = simulate(bucket, [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False])
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.denied, 1)

    def test_remaining_tokens_reported_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_burst_does_not_exceed_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, True, True, True, False],
        )


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        for k in range(1, 10):
            self.assertFalse(bucket.allow(k / 10).allowed, f"early admit at {k / 10}")
        self.assertTrue(bucket.allow(1.0).allowed)

    def test_rate_point_three_admits_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(1.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(1.0 + denied.retry_after_s).allowed)

    def test_rate_point_one_point_one_admits_exactly_at_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=2.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.25)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(0.25 + denied.retry_after_s).allowed)

    def test_large_timestamps_do_not_lose_last_digit(self) -> None:
        base = 1.0e9 + 0.1
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0, start_ts=base)
        self.assertTrue(bucket.allow(base).allowed)
        denied = bucket.allow(base + 1.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(base + 1.0 + denied.retry_after_s).allowed)

    def test_tokens_never_exceed_capacity_on_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        bucket.allow(1000.0)
        self.assertLessEqual(bucket.tokens, 2.0)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_allowed_request_reports_zero_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_denied_request_is_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1000.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.4, places=12)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.allow(0.0)
        bucket.allow(0.5)
        self.assertFalse(bucket.allow(0.5).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_up_to_limit_then_denied(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(limiter, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=1.0)
        simulate(limiter, [0.0, 0.0, 0.0, 0.0])  # 4 admitted in window 0
        # At t=1.5 overlap is 0.5 -> estimate 2.0, so two more fit.
        result = simulate(limiter, [1.5, 1.5])
        self.assertEqual([d.allowed for d in result.decisions], [True, True])
        self.assertFalse(limiter.allow(1.5).allowed)

    def test_retry_after_is_positive_and_admits_at_retry_time(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0)
        simulate(limiter, [0.0, 0.0, 0.0])
        denied = limiter.allow(1.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.allow(1.0 + denied.retry_after_s).allowed)

    def test_retry_after_exact_at_rate_point_three_window(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=0.3)
        self.assertTrue(limiter.allow(0.0).allowed)
        denied = limiter.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.allow(0.1 + denied.retry_after_s).allowed)

    def test_retry_after_exact_at_large_timestamps(self) -> None:
        base = 2.0e9 + 0.7
        limiter = SlidingWindowCounter(limit=2, window_s=1.1)
        self.assertTrue(limiter.allow(base).allowed)
        self.assertTrue(limiter.allow(base).allowed)
        denied = limiter.allow(base + 0.5)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.allow(base + 0.5 + denied.retry_after_s).allowed)

    def test_remaining_reported(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(limiter, [0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0])

    def test_idle_gap_clears_history(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        self.assertTrue(limiter.allow(5.0).allowed)
        self.assertTrue(limiter.allow(5.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_stats_for_bursty_trace(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(result.stats.total, 5)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.4)
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_rejects_non_finite_parameters(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=value, capacity=1.0)
            with self.subTest(value=value), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=value)

    def test_rejects_non_numeric_parameters(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s="1.0", capacity=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)  # type: ignore[arg-type]

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamps_rejected_in_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [1.0, 0.5])

    def test_decreasing_timestamps_rejected_for_sliding_window(self) -> None:
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(limit=1, window_s=1.0), [2.0, 1.0])

    def test_direct_allow_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.allow(2.0)
        with self.assertRaises(ValueError):
            bucket.allow(1.0)
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        limiter.allow(2.0)
        with self.assertRaises(ValueError):
            limiter.allow(1.0)

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, float("nan")])
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [float("inf")])

    def test_equal_timestamps_are_monotonic(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2.0), [1.0, 1.0])
        self.assertEqual(result.stats.allowed, 2)


if __name__ == "__main__":
    unittest.main()
