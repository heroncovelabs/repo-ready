import unittest

from repo_ready.rate_limit_sim_d27o10c_237 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucketBurst(unittest.TestCase):
    def test_full_bucket_absorbs_burst_then_denies(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions[:3]], [2.0, 1.0, 0.0])

    def test_initial_tokens_limit_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0, initial_tokens=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)

    def test_cost_consumes_multiple_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        d = bucket.try_acquire(0.0, cost=4.0)
        self.assertEqual(d, Decision(0.0, True, 0.0, 6.0))
        self.assertFalse(bucket.try_acquire(0.0, cost=7.0).allowed)


class TestTokenBucketRefill(unittest.TestCase):
    def test_refill_is_proportional_to_elapsed_time(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=10.0, initial_tokens=0.0)
        d = bucket.try_acquire(0.25)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        self.assertAlmostEqual(d.remaining, 0.5)
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0, initial_tokens=0.0)
        d = bucket.try_acquire(1000.0)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_fractional_refill_precision(self) -> None:
        bucket = TokenBucket(rate_per_s=3.0, capacity=1.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.1).allowed)
        self.assertTrue(bucket.try_acquire(1.0 / 3.0 + 0.1).allowed)

    def test_start_s_sets_clock_origin(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, initial_tokens=0.0, start_s=10.0)
        self.assertFalse(bucket.try_acquire(10.5).allowed)
        self.assertTrue(bucket.try_acquire(11.5).allowed)


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        d = bucket.try_acquire(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        self.assertEqual(d.remaining, 0.0)

    def test_retry_after_accounts_for_partial_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0, initial_tokens=0.5)
        d = bucket.try_acquire(0.0, cost=2.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.75)

    def test_retry_after_is_zero_when_allowed(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_waiting_retry_after_then_succeeds(self) -> None:
        bucket = TokenBucket(rate_per_s=4.0, capacity=1.0)
        bucket.try_acquire(0.0)
        d = bucket.try_acquire(0.0)
        self.assertTrue(bucket.try_acquire(d.retry_after_s).allowed)


class TestTokenBucketValidation(unittest.TestCase):
    def test_non_positive_rate_rejected(self) -> None:
        for bad in (0, -1.0):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)

    def test_non_positive_capacity_rejected(self) -> None:
        for bad in (0.0, -2.0):
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=bad)

    def test_non_finite_and_non_numeric_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), "1", True, None):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=bad, capacity=1.0)  # type: ignore[arg-type]

    def test_initial_tokens_out_of_range_rejected(self) -> None:
        for bad in (-0.1, 5.0):
            with self.subTest(initial=bad), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=4.0, initial_tokens=bad)

    def test_cost_must_be_positive_and_fit_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=2.5)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.9)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(float("nan"))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_admits_up_to_limit_then_denies(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        self.assertEqual(window.try_acquire(0.0), Decision(0.0, True, 0.0, 1.0))
        self.assertEqual(window.try_acquire(1.0), Decision(1.0, True, 0.0, 0.0))
        denied = window.try_acquire(2.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)

    def test_retry_after_is_until_oldest_expires(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=10.0)
        window.try_acquire(0.0)
        window.try_acquire(4.0)
        d = window.try_acquire(6.5)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 3.5)

    def test_slot_frees_exactly_at_window_end(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=5.0)
        self.assertTrue(window.try_acquire(0.0).allowed)
        self.assertFalse(window.try_acquire(4.999).allowed)
        self.assertTrue(window.try_acquire(5.0).allowed)

    def test_denied_requests_do_not_consume_slots(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=10.0)
        window.try_acquire(0.0)
        self.assertFalse(window.try_acquire(1.0).allowed)
        self.assertFalse(window.try_acquire(2.0).allowed)
        self.assertTrue(window.try_acquire(10.0).allowed)

    def test_non_monotonic_timestamp_rejected(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        window.try_acquire(2.0)
        with self.assertRaises(ValueError):
            window.try_acquire(1.0)

    def test_invalid_parameters_rejected(self) -> None:
        for bad in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=bad, window_s=1.0)  # type: ignore[arg-type]
        for bad in (0.0, -1.0, float("inf")):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=bad)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_with_token_bucket(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.5, 2.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, False, True])
        self.assertEqual(result.total, 5)
        self.assertEqual(result.allowed, 3)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 0.4)

    def test_sliding_window_trace(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(window, [0.0, 0.5, 0.9, 1.0, 1.4])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True, False])
        self.assertEqual(result.rejected, 2)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual((result.total, result.allowed, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_generator_trace_and_monotonic_validation(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), (t * 1.0 for t in (0, 1, 2)))
        self.assertEqual(result.allowed, 3)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate_per_s=1.0, capacity=1.0), [1.0, 0.5])


if __name__ == "__main__":
    unittest.main()


class TestEdgeCases(unittest.TestCase):
    def test_all_denied_trace_has_rejection_rate_one(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=100.0)
        window.try_acquire(0.0)
        result = simulate(window, [1.0, 2.0, 3.0])
        self.assertEqual(result.allowed, 0)
        self.assertEqual(result.rejected, 3)
        self.assertEqual(result.rejection_rate, 1.0)

    def test_timestamp_before_start_s_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_denied_decision_reports_current_tokens(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=4.0, initial_tokens=1.0)
        d = bucket.try_acquire(0.25, cost=2.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.5)

    def test_refill_cap_applies_before_cost(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(1.0, cost=3.0).allowed)
        d = bucket.try_acquire(100.0, cost=3.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0.0)

    def test_sliding_window_slot_reused_after_expiry(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=2.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        self.assertFalse(window.try_acquire(1.5).allowed)
        d = window.try_acquire(2.0)
        self.assertEqual(d, Decision(2.0, True, 0.0, 0.0))
