import math
import unittest

from repo_ready.rate_limit_sim_d25o4_036 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        result = simulate(bucket, [0.0] * 6)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False])
        self.assertEqual(result.stats.allowed, 5)
        self.assertEqual(result.stats.rejected, 1)

    def test_token_bucket_burst_does_not_exceed_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 100.0, 100.0, 100.0])
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, False, True, True, False],
        )

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        result = simulate(counter, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, True, False])
        self.assertEqual(result.decisions[-1].remaining, 0.0)

    def test_remaining_tokens_reported_per_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.remaining for d in result.decisions], [2.0, 1.0, 0.0, 0.0])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        timestamps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        decisions = [bucket.try_acquire(t) for t in timestamps]
        self.assertEqual([d.allowed for d in decisions[:-1]], [False] * 9)
        self.assertTrue(decisions[-1].allowed)
        self.assertEqual(decisions[-1].remaining, 0.0)

    def test_fractional_rate_refill_is_exact_in_decimal(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        # 0.3 tokens/s over 10 s is exactly 3 tokens, capped at capacity 1.
        self.assertTrue(bucket.try_acquire(10.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=2.0)
        decision = bucket.try_acquire(1_000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_token_bucket_retry_admitted_at_exact_retry_time(self) -> None:
        cases = [
            (0.3, 0.0),
            (1.1, 0.0),
            (0.7, 1e9 + 0.1),
            (1.1, 1e12),
            (3.0, 123456.789),
        ]
        for rate, base in cases:
            with self.subTest(rate=rate, base=base):
                bucket = TokenBucket(rate_per_s=rate, capacity=1.0, start_s=base)
                self.assertTrue(bucket.try_acquire(base).allowed)
                denied = bucket.try_acquire(base + 0.01)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retry = bucket.try_acquire(base + 0.01 + denied.retry_after_s)
                self.assertTrue(retry.allowed)

    def test_token_bucket_retry_is_tight(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertAlmostEqual(denied.retry_after_s, 2.0, places=9)

    def test_sliding_window_retry_in_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in [0.0, 0.0, 0.0, 0.0]:
            counter.try_acquire(t)
        denied = counter.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75, places=12)
        self.assertTrue(counter.try_acquire(0.5 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_within_current_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in [0.0, 0.0, 0.0, 0.0]:
            counter.try_acquire(t)
        for t in [1.5, 1.5]:
            self.assertTrue(counter.try_acquire(t).allowed)
        denied = counter.try_acquire(1.5)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.25, places=12)
        self.assertTrue(counter.try_acquire(1.5 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_admitted_at_exact_retry_time(self) -> None:
        for limit, window, base in [(3, 1.0, 0.0), (5, 0.3, 1e9), (2, 1.1, 1e12)]:
            with self.subTest(limit=limit, window=window, base=base):
                counter = SlidingWindowCounter(limit=limit, window_s=window)
                for k in range(limit):
                    self.assertTrue(counter.try_acquire(base + 0.01 * k).allowed)
                denied = counter.try_acquire(base + 0.05)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(
                    counter.try_acquire(base + 0.05 + denied.retry_after_s).allowed
                )


class TestSlidingWindowEstimate(unittest.TestCase):
    def test_previous_window_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in [0.0, 0.0, 0.0, 0.0]:
            counter.try_acquire(t)
        # Halfway through the next window the previous 4 count as 2.
        first = counter.try_acquire(1.5)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 1.0)


class TestSimulation(unittest.TestCase):
    def test_result_contains_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        result = simulate(bucket, [0.0, 0.0, 0.0, 1.0])
        self.assertIsInstance(result, SimulationResult)
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))
        self.assertEqual(result.stats.total, 4)
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.rejected, 1)
        self.assertAlmostEqual(result.stats.rejection_rate, 0.25)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_same_trace_gives_same_decisions(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.2, 0.9, 1.4, 1.4]
        first = simulate(TokenBucket(2.0, 2.0), trace)
        second = simulate(TokenBucket(2.0, 2.0), trace)
        self.assertEqual(first, second)


class TestInvalidParameters(unittest.TestCase):
    def assertRejects(self, factory) -> None:
        with self.assertRaises(ValueError):
            factory()

    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1.0):
            with self.subTest(rate=rate):
                self.assertRejects(lambda rate=rate: TokenBucket(rate, 1.0))

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity):
                self.assertRejects(lambda capacity=capacity: TokenBucket(1.0, capacity))

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        self.assertRejects(lambda: TokenBucket(1.0, 0.5))

    def test_non_finite_parameters_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                self.assertRejects(lambda value=value: TokenBucket(value, 1.0))
                self.assertRejects(lambda value=value: TokenBucket(1.0, value))
                self.assertRejects(lambda value=value: TokenBucket(1.0, 1.0, start_s=value))
                self.assertRejects(lambda value=value: SlidingWindowCounter(value, 1.0))
                self.assertRejects(lambda value=value: SlidingWindowCounter(1, value))

    def test_boolean_and_non_numeric_parameters_rejected(self) -> None:
        for value in (True, "1.0", None):
            with self.subTest(value=value):
                self.assertRejects(lambda value=value: TokenBucket(value, 1.0))
                self.assertRejects(lambda value=value: SlidingWindowCounter(value, 1.0))

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0):
            with self.subTest(window=window):
                self.assertRejects(lambda window=window: SlidingWindowCounter(3, window))

    def test_sliding_window_rejects_limit_below_one(self) -> None:
        self.assertRejects(lambda: SlidingWindowCounter(0, 1.0))
        self.assertRejects(lambda: SlidingWindowCounter(0.5, 1.0))

    def test_non_monotonic_trace_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 5.0), SlidingWindowCounter(5, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                with self.assertRaises(ValueError):
                    simulate(limiter, [1.0, 2.0, 1.5])

    def test_non_finite_timestamp_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(1.0, 5.0), [0.0, bad])

    def test_timestamp_before_start_rejected(self) -> None:
        bucket = TokenBucket(1.0, 5.0, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_boolean_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 5.0), [True])


if __name__ == "__main__":
    unittest.main()
