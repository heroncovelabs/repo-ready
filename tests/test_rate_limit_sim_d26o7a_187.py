import unittest

from repo_ready.rate_limit_sim_d26o7a_187 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5, start_time=0.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_remaining_tokens_reported_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        remaining = [bucket.try_acquire(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_capacity_caps_refill_after_long_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertTrue(bucket.try_acquire(1000.0).allowed)
        self.assertFalse(bucket.try_acquire(1000.0).allowed)


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10)
        for _ in range(10):
            bucket.try_acquire(0.0)
        # Ten refills of 0.1 s at 1 token/s must reach exactly one token,
        # where plain float accumulation yields 0.9999999999999999.
        stamps = [k / 10 for k in range(1, 11)]
        decisions = [bucket.try_acquire(t) for t in stamps]
        self.assertTrue(decisions[-1].allowed)
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_fractional_rate_0_3_refills_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 1 token at 0.3/s takes 10/3 s; 3.3333... is exact in rationals, so
        # the boundary admits at the float just above it and denies just below.
        self.assertFalse(bucket.try_acquire(3.3).allowed)
        self.assertTrue(bucket.try_acquire(3.4).allowed)

    def test_rate_1_1_ten_refills_of_point_one_give_exact_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=10)
        for _ in range(10):
            bucket.try_acquire(0.0)
        # Ten 0.1 s refills at 1.1 tokens/s add exactly 1.1 tokens.
        decisions = [bucket.try_acquire(k / 10) for k in range(1, 11)]
        self.assertFalse(any(d.allowed for d in decisions[:-1]))
        self.assertTrue(decisions[-1].allowed)
        self.assertAlmostEqual(decisions[-1].remaining, 0.1, places=12)

    def test_large_timestamps_keep_refill_precision(self) -> None:
        base = 1.0e9
        bucket = TokenBucket(rate_per_s=0.3, capacity=1, start_time=base)
        self.assertTrue(bucket.try_acquire(base).allowed)
        retry = bucket.try_acquire(base + 1.0).retry_after_s
        self.assertGreater(retry, 0.0)
        self.assertTrue(bucket.try_acquire(base + 1.0 + retry).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_zero_wait(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)

    def test_retry_after_admits_exactly_at_return_time(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.0, 1 / 3):
            for start in (0.0, 12345.678, 1.0e9 + 0.1):
                bucket = TokenBucket(rate_per_s=rate, capacity=1, start_time=start)
                bucket.try_acquire(start)
                now = start + 0.05
                denied = bucket.try_acquire(now)
                self.assertFalse(denied.allowed, (rate, start))
                back = now + denied.retry_after_s
                self.assertTrue(
                    bucket.try_acquire(back).allowed,
                    f"rate={rate} start={start} retry={denied.retry_after_s}",
                )

    def test_retry_after_zero_when_token_available(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_admits_up_to_limit_within_one_window(self) -> None:
        limiter = SlidingWindowCounter(limit=3, window_s=10.0)
        results = [limiter.try_acquire(1.0 + i * 0.1).allowed for i in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_previous_window_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            limiter.try_acquire(5.0)  # window 0 holds 8
        # At t=15 the overlap share of window 0 is 0.5 -> estimate 4 + 0 curr.
        d = limiter.try_acquire(15.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 5.0)  # limit 10 - (4 + 1)
        # At t=10 (window boundary) previous weight is 1.0 -> estimate 8.
        limiter2 = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            limiter2.try_acquire(5.0)
        self.assertEqual(limiter2.try_acquire(10.0).remaining, 1.0)

    def test_retry_after_within_window_admits_at_return_time(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            limiter.try_acquire(0.0)
        denied = limiter.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.try_acquire(1.0 + denied.retry_after_s).allowed)

    def test_retry_after_crosses_window_when_current_full(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.try_acquire(0.5)
        limiter.try_acquire(0.5)
        denied = limiter.try_acquire(0.6)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.try_acquire(0.6 + denied.retry_after_s).allowed)

    def test_retry_after_fractional_window_admits_exactly(self) -> None:
        for window in (0.3, 1.1, 2.5):
            limiter = SlidingWindowCounter(limit=3, window_s=window, start_time=1.0e9)
            for _ in range(3):
                limiter.try_acquire(1.0e9)
            now = 1.0e9 + window / 7
            denied = limiter.try_acquire(now)
            self.assertFalse(denied.allowed, window)
            self.assertGreater(denied.retry_after_s, 0.0)
            self.assertTrue(
                limiter.try_acquire(now + denied.retry_after_s).allowed,
                f"window={window}",
            )

    def test_limit_one_recovers_after_retry_wait(self) -> None:
        limiter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(limiter.try_acquire(0.0).allowed)
        denied = limiter.try_acquire(0.2)
        self.assertFalse(denied.allowed)
        self.assertTrue(limiter.try_acquire(0.2 + denied.retry_after_s).allowed)


class TestSimulate(unittest.TestCase):
    def test_burst_trace_per_request_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate(bucket, trace)
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.denied, 3)
        self.assertAlmostEqual(result.rejection_rate, 3 / 7)
        self.assertEqual(result.longest_denial_streak, 2)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, False],
        )

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1), [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.rejection_rate, 0.0)

    def test_sliding_window_trace_stats(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=10.0)
        result = simulate(limiter, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(result.denied, 2)
        self.assertGreater(result.decisions[2].retry_after_s, 0.0)

    def test_non_monotonic_trace_rejected_without_mutating_limiter(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.try_acquire(0.0).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_rejects_non_finite_and_bool_parameters(self) -> None:
        bad_values = (float("nan"), float("inf"), True)
        for value in bad_values:
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=value, capacity=1)
            with self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=value)
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=value)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_rejects_non_finite_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        for ts in (float("nan"), float("inf"), "1.0"):
            with self.assertRaises(ValueError):
                bucket.try_acquire(ts)
            with self.assertRaises(ValueError):
                simulate(bucket, [ts])

    def test_token_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_sliding_window_rejects_decreasing_timestamp(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        limiter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire(4.0)

    def test_first_request_before_start_time_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, start_time=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)


if __name__ == "__main__":
    unittest.main()
