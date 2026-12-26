import math
import time
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d26o7a_075 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

LARGE_BASES = (0.0, 1_000_000.0, 1_700_000_000.0, 1e12)
RATES = (0.3, 1.1, 7.0, 0.1, 3.7)


class TestTokenBucketBurst(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_idle_time_does_not_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=3.0)
        for _ in range(3):
            bucket.try_acquire(0.0)
        # A long idle period refills to capacity only, not beyond it.
        decisions = [bucket.try_acquire(1000.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True] * 3 + [False])

    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        first = bucket.try_acquire(0.0)
        second = bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertEqual(first.remaining, 1.0)
        self.assertEqual(second.remaining, 0.0)
        self.assertEqual(denied.remaining, 0.0)


class TestTokenBucketRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        results = [bucket.try_acquire(0.1 * step) for step in range(1, 11)]
        self.assertEqual([d.allowed for d in results], [False] * 9 + [True])

    def test_ten_refills_of_0_1_with_accumulated_timestamps(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10.0)
        for _ in range(10):
            bucket.try_acquire(0.0)
        now = 0.0
        for _ in range(9):
            now += 0.1
            self.assertFalse(bucket.try_acquire(now).allowed)
        now += 0.1
        self.assertTrue(bucket.try_acquire(now).allowed)

    def test_fractional_rates_refill_exactly_at_large_timestamps(self) -> None:
        for rate in RATES:
            for base in LARGE_BASES:
                with self.subTest(rate=rate, base=base):
                    bucket = TokenBucket(rate_per_s=rate, capacity=1.0)
                    bucket.try_acquire(base)
                    # Refill of a full token takes exactly 1/rate seconds.
                    self.assertTrue(
                        bucket.try_acquire(base + 1.0 / rate).allowed
                    )


class TestTokenBucketRetryAfter(unittest.TestCase):
    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)

    def test_retry_after_is_never_zero_for_denials(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        for now in (0.0, 0.25, 0.5, 0.9999):
            with self.subTest(now=now):
                denied = bucket.try_acquire(now)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)

    def test_request_after_exact_retry_after_is_admitted(self) -> None:
        for rate in RATES:
            for base in LARGE_BASES:
                with self.subTest(rate=rate, base=base):
                    bucket = TokenBucket(rate_per_s=rate, capacity=2.0)
                    bucket.try_acquire(base)
                    bucket.try_acquire(base)
                    denied = bucket.try_acquire(base)
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    retry_at = base + denied.retry_after_s
                    self.assertTrue(bucket.try_acquire(retry_at).allowed)

    def test_retry_after_is_zero_for_admissions(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)


class TestSlidingWindowBurst(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        decisions = [counter.try_acquire(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_previous_window_weight_decays_across_boundary(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=1.0)
        for _ in range(4):
            counter.try_acquire(0.0)
        # At the boundary the previous window still counts in full.
        self.assertFalse(counter.try_acquire(1.0).allowed)
        # Halfway through, only half of the previous window (2) still counts.
        self.assertTrue(counter.try_acquire(1.5).allowed)
        self.assertTrue(counter.try_acquire(1.5).allowed)
        self.assertFalse(counter.try_acquire(1.5).allowed)

    def test_remaining_allowance_reported(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 1.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 0.0)
        self.assertEqual(counter.try_acquire(0.0).remaining, 0.0)


class TestSlidingWindowRetryAfter(unittest.TestCase):
    def test_retry_after_matches_time_until_load_drops(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        counter.try_acquire(0.0)
        counter.try_acquire(0.0)
        denied = counter.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        # Previous count 2 must decay to 1 before one more fits: x = 0.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)

    def test_retry_after_is_never_zero_for_denials(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3)
        counter.try_acquire(0.0)
        for now in (0.0, 0.01, 0.2, 0.29):
            with self.subTest(now=now):
                denied = counter.try_acquire(now)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)

    def test_request_after_exact_retry_after_is_admitted(self) -> None:
        for window_s in (0.3, 1.0, 1.1, 60.0):
            for limit in (1, 2, 5):
                for base in LARGE_BASES:
                    with self.subTest(window_s=window_s, limit=limit, base=base):
                        counter = SlidingWindowCounter(limit=limit, window_s=window_s)
                        for _ in range(limit):
                            self.assertTrue(counter.try_acquire(base).allowed)
                        denied = counter.try_acquire(base)
                        self.assertFalse(denied.allowed)
                        self.assertGreater(denied.retry_after_s, 0.0)
                        retry_at = base + denied.retry_after_s
                        self.assertTrue(counter.try_acquire(retry_at).allowed)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        trace = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 2.0]
        result = simulate(bucket, trace)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(len(result.decisions), len(trace))
        self.assertTrue(all(isinstance(d, Decision) for d in result.decisions))
        self.assertEqual(
            [d.timestamp for d in result.decisions], trace
        )
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, False, True],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 3 / 7)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_simulate_drives_sliding_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(counter, [0.0, 0.0, 0.0, 0.5])
        self.assertEqual(result.stats.allowed, 2)
        self.assertEqual(result.stats.denied, 2)
        self.assertEqual(result.stats.rejection_rate, 0.5)

    def test_simulate_accepts_equal_timestamps(self) -> None:
        result = simulate(TokenBucket(1.0, 2.0), [1.0, 1.0])
        self.assertEqual(result.stats.allowed, 2)


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf, -math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_token_bucket_rejects_bool_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_sliding_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_integer_limit(self) -> None:
        for limit in (1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window_s in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_numeric_timestamp_rejected(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        for now in (math.nan, math.inf, "1.0", None, True):
            with self.subTest(now=now), self.assertRaises(ValueError):
                bucket.try_acquire(now)


class TestMonotonicity(unittest.TestCase):
    def test_token_bucket_rejects_time_going_backwards(self) -> None:
        bucket = TokenBucket(1.0, 1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_sliding_window_rejects_time_going_backwards(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_simulate_rejects_unsorted_trace_without_mutating_limiter(self) -> None:
        bucket = TokenBucket(1.0, 2.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertIsNone(bucket.last_timestamp)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_simulate_rejects_trace_before_limiter_clock(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        counter.try_acquire(10.0)
        with self.assertRaises(ValueError):
            simulate(counter, [9.0])

    def test_simulate_rejects_non_finite_trace_value(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1.0, 1.0), [0.0, math.nan])


class TestNoWallClock(unittest.TestCase):
    def test_limiters_never_read_wall_clock(self) -> None:
        def forbidden(*args: object, **kwargs: object) -> float:
            raise AssertionError("wall clock must not be read")

        with mock.patch.object(time, "time", forbidden), mock.patch.object(
            time, "monotonic", forbidden
        ), mock.patch.object(time, "perf_counter", forbidden):
            bucket = TokenBucket(1.0, 2.0)
            simulate(bucket, [0.0, 0.5, 1.0])
            counter = SlidingWindowCounter(2, 1.0)
            simulate(counter, [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
