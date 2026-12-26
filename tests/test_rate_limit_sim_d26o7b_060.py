import unittest

from repo_ready.rate_limit_sim_d26o7b_060 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions, stats = simulate(bucket, [0.0] * 7)
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)
        self.assertEqual(stats.allowed, 5)
        self.assertEqual(stats.denied, 2)
        self.assertAlmostEqual(stats.rejection_rate, 2 / 7)

    def test_sliding_window_absorbs_up_to_limit_in_one_window(self):
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions, stats = simulate(window, [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual(stats.total, 5)

    def test_burst_then_quiet_period_restores_capacity(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        decisions, _ = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 10.0])
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False, True])
        self.assertEqual(decisions[-1].remaining, 2.0)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        t = 0.0
        for _ in range(10):
            t += 0.1
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_ten_refills_of_point_one_with_multiplication(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.9).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_partial_refill_is_denied(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.5).allowed)

    def test_refill_is_capped_at_capacity(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_retry_after_exact_admission_at_rates_0_3_and_1_1(self):
        for rate in (0.3, 1.1):
            for start in (0.0, 1.0e9 + 0.123):
                bucket = TokenBucket(rate_per_s=rate, capacity=1.0, start_s=start)
                self.assertTrue(bucket.try_acquire(start).allowed)
                denied = bucket.try_acquire(start)
                self.assertFalse(denied.allowed)
                self.assertTrue(
                    bucket.try_acquire(start + denied.retry_after_s).allowed,
                    msg=f"rate={rate} start={start}",
                )

    def test_retry_after_exact_admission_sliding_window_large_timestamps(self):
        for window in (0.3, 1.1):
            base = 1.0e9 + 0.7
            counter = SlidingWindowCounter(limit=2, window_s=window, start_s=base)
            counter.try_acquire(base)
            counter.try_acquire(base)
            denied = counter.try_acquire(base)
            self.assertFalse(denied.allowed)
            self.assertGreater(denied.retry_after_s, 0.0)
            self.assertTrue(counter.try_acquire(base + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_token_bucket_never_reports_zero_wait(self):
        bucket = TokenBucket(rate_per_s=3.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1 / 3)

    def test_retry_after_is_time_to_next_token(self):
        bucket = TokenBucket(rate_per_s=2.0, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25)

    def test_allowed_request_reports_zero_retry_after(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_sliding_window_retry_after_is_time_until_previous_count_decays(self):
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        # at t=10 the estimate is 2 * 1.0 + 0 = 2, so one more needs overlap
        # <= 0.5, i.e. t=15 (the previous count decays to 1).
        denied = counter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 5.0)
        self.assertTrue(counter.try_acquire(15.0).allowed)

    def test_sliding_window_partial_overlap_retry(self):
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(0.0)
        counter.try_acquire(5.0)
        denied = counter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # estimate at t=10 is 2*1.0 + 0 = 2; it falls to 1 at t=15
        self.assertAlmostEqual(denied.retry_after_s, 5.0)
        self.assertTrue(counter.try_acquire(15.0).allowed)

    def test_sliding_window_weighted_estimate_admits_before_window_end(self):
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for t in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0):
            self.assertTrue(counter.try_acquire(t).allowed)
        # previous=10; at t=15 overlap is 0.5 so estimate 5 -> 5 admissions fit
        results = [counter.try_acquire(15.0).allowed for _ in range(6)]
        self.assertEqual(results, [True] * 5 + [False])


class TestDecisionsAndStats(unittest.TestCase):
    def test_remaining_tokens_reported(self):
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions, _ = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])

    def test_remaining_sliding_window(self):
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions, stats = simulate(counter, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in decisions], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(stats.rejection_rate, 0.25)

    def test_empty_trace_has_zero_rejection_rate(self):
        _, stats = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((stats.total, stats.allowed, stats.denied, stats.rejection_rate), (0, 0, 0, 0.0))

    def test_decisions_carry_timestamps(self):
        decisions, _ = simulate(TokenBucket(1.0, 1.0), [0.0, 0.5])
        self.assertEqual([d.time_s for d in decisions], [0.0, 0.5])


class TestValidation(unittest.TestCase):
    def assertInvalid(self, factory):
        with self.assertRaises(ValueError):
            factory()

    def test_token_bucket_rejects_non_positive_rate(self):
        for rate in (0.0, -1.0):
            self.assertInvalid(lambda rate=rate: TokenBucket(rate, 1.0))

    def test_token_bucket_rejects_bad_capacity(self):
        for cap in (0.0, -2.0, 0.5):
            self.assertInvalid(lambda cap=cap: TokenBucket(1.0, cap))

    def test_non_finite_and_bool_parameters_rejected(self):
        self.assertInvalid(lambda: TokenBucket(float("nan"), 1.0))
        self.assertInvalid(lambda: TokenBucket(float("inf"), 1.0))
        self.assertInvalid(lambda: TokenBucket(True, 1.0))
        self.assertInvalid(lambda: TokenBucket("1.0", 1.0))
        self.assertInvalid(lambda: TokenBucket(1.0, 1.0, start_s=-1.0))

    def test_sliding_window_rejects_bad_limit_and_window(self):
        self.assertInvalid(lambda: SlidingWindowCounter(0, 1.0))
        self.assertInvalid(lambda: SlidingWindowCounter(2.5, 1.0))
        self.assertInvalid(lambda: SlidingWindowCounter(True, 1.0))
        self.assertInvalid(lambda: SlidingWindowCounter(1, 0.0))
        self.assertInvalid(lambda: SlidingWindowCounter(1, float("nan")))

    def test_non_monotonic_trace_rejected_token_bucket(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [1.0, 0.5])

    def test_non_monotonic_trace_rejected_sliding_window(self):
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [2.0, 1.0])

    def test_direct_backwards_timestamp_rejected(self):
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(5.0)
        self.assertInvalid(lambda: bucket.try_acquire(4.0))
        counter = SlidingWindowCounter(1, 1.0)
        counter.try_acquire(5.0)
        self.assertInvalid(lambda: counter.try_acquire(4.0))

    def test_invalid_trace_values_rejected(self):
        self.assertInvalid(lambda: simulate(TokenBucket(1.0, 1.0), [float("nan")]))
        self.assertInvalid(lambda: simulate(TokenBucket(1.0, 1.0), [-0.5]))
        self.assertInvalid(lambda: simulate(TokenBucket(1.0, 1.0), [None]))


if __name__ == "__main__":
    unittest.main()
