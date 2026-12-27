import unittest

from repo_ready.rate_limit_sim_d27o9a_112 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_capacity_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, start_s=0.0)
        result = simulate(bucket, [0.0] * 7)
        allowed = [d.allowed for d in result.decisions]
        self.assertEqual(allowed, [True] * 5 + [False] * 2)
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 7)

    def test_remaining_tokens_reported_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_bucket_refills_only_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3)
        bucket.allow(0.0)
        decision = bucket.allow(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        # rate 0.1 tokens/s over ten 1-second steps refills exactly one token.
        bucket = TokenBucket(rate_per_s=0.1, capacity=10, start_s=0.0)
        for _ in range(10):
            bucket.allow(0.0)  # drain to zero
        self.assertEqual(bucket.allow(0.0).allowed, False)
        decision = None
        for step in range(1, 11):
            decision = bucket.allow(float(step))
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_accumulates_exactly_at_rate_0_3(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, start_s=0.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        # 0.3 tokens/s * 10 s == 3 tokens, capped at capacity 1.
        self.assertTrue(bucket.allow(10.0).allowed)

    def test_exact_retry_admitted_at_rate_0_3_large_timestamp(self) -> None:
        start = 1.7e9 + 0.1
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, start_s=start)
        self.assertTrue(bucket.allow(start).allowed)
        denied = bucket.allow(start + 0.5)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(bucket.allow(start + 0.5 + denied.retry_after_s).allowed)

    def test_exact_retry_admitted_at_rate_1_1(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=1, start_s=0.0)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.allow(denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_reports_zero_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=1e-12, capacity=1, start_s=1e15)
        self.assertTrue(bucket.allow(1e15).allowed)
        denied = bucket.allow(1e15)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_matches_refill_time(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1, start_s=0.0)
        bucket.allow(0.0)
        denied = bucket.allow(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(bucket.allow(2.0).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        self.assertEqual(bucket.allow(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_is_admitted_exactly(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=1.0, start_s=0.0)
        for t in (0.1, 0.2, 0.3):
            self.assertTrue(limiter.allow(t).allowed)
        denied = limiter.allow(0.4)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.allow(0.4 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_across_window_boundary(self) -> None:
        # Two admits in window 0, limit 2: window 1 starts with prev=2 and needs
        # the overlap share to drop before the next admit.
        limiter = SlidingWindowCounter(limit=2, window_s=1.0, start_s=0.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.allow(0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_waits_two_windows_when_current_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0, start_s=0.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        denied = limiter.allow(1.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.allow(1.0 + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_previous_window_weighted_by_overlap(self) -> None:
        # Limit 4: 4 admits at t=0 in window 0. At t=1.5 (window 1, halfway)
        # estimate = 4 * 0.5 = 2, so two more requests fit and then deny.
        limiter = SlidingWindowCounter(limit=4, window_s=1.0, start_s=0.0)
        for _ in range(4):
            self.assertTrue(limiter.allow(0.0).allowed)
        results = [limiter.allow(1.5).allowed for _ in range(3)]
        self.assertEqual(results, [True, True, False])

    def test_current_window_counts_fully(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0, start_s=0.0)
        self.assertTrue(limiter.allow(1.0).allowed)
        self.assertTrue(limiter.allow(2.0).allowed)
        decision = limiter.allow(3.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_previous_count_expires_after_two_windows(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0, start_s=0.0)
        limiter.allow(0.0)
        limiter.allow(0.0)
        self.assertTrue(limiter.allow(2.0).allowed)
        self.assertTrue(limiter.allow(2.0).allowed)

    def test_simulate_reports_stats(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(limiter, [0.0, 0.1, 0.2, 0.3])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.rejected, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)


class TestSimulateTrace(unittest.TestCase):
    def test_decisions_carry_time_and_retry(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        result = simulate(bucket, [0.0, 0.25])
        self.assertEqual([d.time_s for d in result.decisions], [0.0, 0.25])
        self.assertTrue(result.decisions[0].allowed)
        self.assertFalse(result.decisions[1].allowed)
        self.assertAlmostEqual(result.decisions[1].retry_after_s, 0.75)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_non_finite_rate_rejected(self) -> None:
        for rate in (float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_bool_rate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.5, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, float("nan")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=1, start_s=float("inf"))


class TestInvalidTraces(unittest.TestCase):
    def test_non_monotonic_trace_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [1.0, 0.5])

    def test_non_monotonic_trace_rejected_before_processing(self) -> None:
        limiter = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(limiter, [1.0, 2.0, 1.5])
        # Fail-closed: nothing was consumed from the bucket.
        self.assertTrue(limiter.allow(2.0).allowed)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, float("nan")])

    def test_allow_rejects_time_before_previous_call(self) -> None:
        limiter = SlidingWindowCounter(limit=5, window_s=1.0)
        limiter.allow(2.0)
        with self.assertRaises(ValueError):
            limiter.allow(1.0)

    def test_token_bucket_allow_rejects_time_before_previous_call(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        bucket.allow(2.0)
        with self.assertRaises(ValueError):
            bucket.allow(1.0)


if __name__ == "__main__":
    unittest.main()
