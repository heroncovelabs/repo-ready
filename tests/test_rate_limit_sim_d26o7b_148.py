import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_148 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.try_acquire(10.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_token_bucket_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.tokens, 2.0)
        bucket.try_acquire(1000.0)
        self.assertEqual(bucket.tokens, 2.0)

    def test_sliding_window_admits_up_to_limit_in_one_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        allowed = [counter.try_acquire(0.25).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, True, False])

    def test_sliding_window_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(0.5).allowed)
        # Halfway into the next window the previous 10 count as 5.
        allowed = [counter.try_acquire(1.5).allowed for _ in range(6)]
        self.assertEqual(allowed, [True, True, True, True, True, False])

    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 10.0]
        result = simulate_trace(bucket, trace)
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, True, False, False, True])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        # Ten refill instants 0.1 s apart (i * 0.1) add exactly one token.
        self.assertTrue(bucket.try_acquire(10 * 0.1).allowed)

    def test_point_one_rate_ten_one_second_refills_give_one_token(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        for i in range(1, 10):
            self.assertFalse(bucket.try_acquire(float(i)).allowed)
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_refill_steps_accumulate_exactly(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10)
        for _ in range(10):
            bucket.try_acquire(0.0)
        for i in range(1, 10):
            # After i refills of 0.1 s each, i/10 of a token has accrued.
            self.assertFalse(bucket.try_acquire(i * 0.1).allowed)
        # The tenth refill completes exactly one whole token.
        self.assertTrue(bucket.try_acquire(10 * 0.1).allowed)

    def test_rate_point_three_refill_is_exact(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(0.0 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def _assert_admitted_at_retry(self, make, start: float) -> None:
        limiter = make()
        first = limiter.try_acquire(start)
        self.assertTrue(first.allowed)
        denied = None
        # Drain the limiter until a denial occurs at the same timestamp.
        for _ in range(10_000):
            denied = limiter.try_acquire(start)
            if not denied.allowed:
                break
        self.assertIsNotNone(denied)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(limiter.try_acquire(start + denied.retry_after_s).allowed)

    def test_token_bucket_retry_admits_at_rate_point_three(self) -> None:
        self._assert_admitted_at_retry(lambda: TokenBucket(rate=0.3, capacity=1), 0.0)

    def test_token_bucket_retry_admits_at_rate_one_point_one(self) -> None:
        self._assert_admitted_at_retry(lambda: TokenBucket(rate=1.1, capacity=2), 5.0)

    def test_token_bucket_retry_admits_at_large_timestamp(self) -> None:
        self._assert_admitted_at_retry(lambda: TokenBucket(rate=0.3, capacity=1), 1.7e9 + 0.1)

    def test_sliding_window_retry_admits_at_retry_time(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.try_acquire(0.5)
        denied = counter.try_acquire(1.0)
        self.assertFalse(denied.allowed)
        # Previous window holds 10 admissions: 10 * (1 - f) + 0 + 1 <= 10 at f = 0.1.
        self.assertAlmostEqual(denied.retry_after_s, 0.1, places=12)
        self.assertTrue(counter.try_acquire(1.0 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admits_at_large_timestamp(self) -> None:
        base = 1.7e9 + 0.3
        counter = SlidingWindowCounter(limit=3, window_s=1.1)
        for _ in range(3):
            counter.try_acquire(base)
        denied = counter.try_acquire(base)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(base + denied.retry_after_s).allowed)

    def test_denied_request_never_told_to_wait_zero(self) -> None:
        for rate in (0.3, 1.1, 7.0):
            bucket = TokenBucket(rate=rate, capacity=1)
            bucket.try_acquire(1e9)
            denied = bucket.try_acquire(1e9)
            self.assertFalse(denied.allowed)
            self.assertGreater(denied.retry_after_s, 0.0)

    def test_token_bucket_retry_value_is_exact_refill_time(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=1)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 0.5, places=12)

    def test_allowed_decision_has_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)


class TestTraceSimulation(unittest.TestCase):
    def test_empty_trace_has_zero_stats(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_decisions_carry_remaining_tokens(self) -> None:
        result = simulate_trace(TokenBucket(rate=1.0, capacity=3), [0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0])


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf, -math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_token_bucket_rejects_bad_capacity(self) -> None:
        for capacity in (0, -2, 0.5, math.nan, True):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 0.5, math.inf):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.nan):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=5, window_s=window)

    def test_non_numeric_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate="1.0", capacity=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=None, window_s=1.0)  # type: ignore[arg-type]

    def test_non_finite_timestamp_rejected(self) -> None:
        for limiter in (TokenBucket(rate=1.0, capacity=1),
                        SlidingWindowCounter(limit=1, window_s=1.0)):
            with self.subTest(limiter=type(limiter).__name__), self.assertRaises(ValueError):
                limiter.try_acquire(math.nan)

    def test_token_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        bucket.try_acquire(10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_sliding_window_rejects_decreasing_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_acquire(10.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(9.0)

    def test_simulate_rejects_non_monotonic_trace_before_processing(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [1.0, 2.0, 1.5])
        # Nothing was consumed because the trace was rejected up front.
        self.assertEqual(bucket.tokens, 5.0)

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=5), [0.0, math.inf])


if __name__ == "__main__":
    unittest.main()
