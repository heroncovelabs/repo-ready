import math
import unittest

from repo_ready.rate_limit_sim_d26o7a_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(10.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[4].remaining, 0.0)
        self.assertGreater(decisions[5].retry_after_s, 0.0)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=10.0)
        decisions = [counter.try_acquire(1.0) for _ in range(4)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual(decisions[2].remaining, 0.0)

    def test_sliding_window_weights_previous_window_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(8):
            self.assertTrue(counter.try_acquire(1.0).allowed)
        # At t=15 the previous window (8 admitted) overlaps by 0.5: estimate 4 + 0.
        # Admitting 6 more gives 4 + 6 = 10, which is within the limit.
        for _ in range(6):
            self.assertTrue(counter.try_acquire(15.0).allowed)
        self.assertFalse(counter.try_acquire(15.0).allowed)

    def test_simulate_trace_bursty_stats(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0]
        stats = simulate_trace(bucket, trace)
        self.assertEqual(stats.total, 7)
        # 3 burst tokens at t=0, then 2 refilled by t=2.
        self.assertEqual(stats.allowed, 5)
        self.assertEqual(stats.denied, 2)
        self.assertAlmostEqual(stats.rejection_rate, 2 / 7)
        self.assertEqual(len(stats.decisions), 7)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_point_one_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10.0, initial_tokens=0.0, start=0.0)
        t = 0.0
        for _ in range(9):
            t += 0.1  # accumulated float timestamps carry rounding noise
            self.assertFalse(bucket.try_acquire(t).allowed)
        t += 0.1
        decision = bucket.try_acquire(t)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_refill_of_point_one_rate_over_ten_seconds_is_exact(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=5.0, initial_tokens=0.0)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(10.0).allowed)
        self.assertFalse(bucket.try_acquire(10.0).allowed)

    def test_fractional_rates_refill_without_drift_at_large_timestamps(self) -> None:
        for rate in (0.3, 1.1):
            base = 1.7e9
            bucket = TokenBucket(rate=rate, capacity=1.0, initial_tokens=0.0, start=base)
            denied = bucket.try_acquire(base)
            self.assertFalse(denied.allowed)
            self.assertTrue(bucket.try_acquire(base + denied.retry_after_s).allowed, rate)

    def test_partial_refill_reports_fractional_remaining(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=10.0, initial_tokens=0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.25)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 0.5)

    def test_sliding_window_rate_of_point_three_refills_exactly(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=0.3)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        denied = counter.try_acquire(0.1)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(counter.try_acquire(0.1 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_gets_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)
        self.assertAlmostEqual(decision.retry_after_s, 1.0)

    def test_retry_at_exactly_retry_after_is_admitted_token_bucket(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.0):
            for now in (0.0, 12.5, 1.7e9, 1e12 + 0.1):
                bucket = TokenBucket(rate=rate, capacity=1.0)
                bucket.try_acquire(now)
                denied = bucket.try_acquire(now)
                self.assertFalse(denied.allowed)
                retry_at = now + denied.retry_after_s
                self.assertTrue(
                    bucket.try_acquire(retry_at).allowed,
                    f"rate={rate} now={now} retry_after={denied.retry_after_s}",
                )

    def test_retry_just_before_retry_after_is_denied_token_bucket(self) -> None:
        bucket = TokenBucket(rate=1.1, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        earlier = 0.0 + denied.retry_after_s * (1 - 1e-6)
        self.assertFalse(bucket.try_acquire(earlier).allowed)

    def test_retry_at_exactly_retry_after_is_admitted_sliding_window(self) -> None:
        for window in (0.3, 1.1, 7.0):
            for now in (0.0, 1.7e9):
                counter = SlidingWindowCounter(limit=2, window_s=window)
                counter.try_acquire(now)
                counter.try_acquire(now)
                denied = counter.try_acquire(now)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(counter.try_acquire(now + denied.retry_after_s).allowed)

    def test_sliding_window_retry_after_after_previous_window_fills(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10.0)
        for _ in range(4):
            counter.try_acquire(9.0)
        denied = counter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # previous=4 at offset 0 -> estimate 4; needs estimate <= 3 -> offset 0.25.
        self.assertAlmostEqual(denied.retry_after_s, 2.5)
        self.assertTrue(counter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_spans_into_next_window(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10.0)
        counter.try_acquire(10.0)
        counter.try_acquire(10.0)
        denied = counter.try_acquire(10.0)
        self.assertFalse(denied.allowed)
        # Current window already holds the whole limit, so the earliest
        # admission is in window [20, 30) once the previous count halves to 1.
        self.assertAlmostEqual(denied.retry_after_s, 15.0)
        self.assertTrue(counter.try_acquire(10.0 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)


class TestMonotonicAndValidation(unittest.TestCase):
    def test_decreasing_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_simulate_trace_rejects_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [1.0, 0.5])

    def test_simulate_trace_rejects_malformed_request(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(TokenBucket(rate=1.0, capacity=1.0), [(1.0, 1.0, 1.0)])

    def test_non_positive_or_non_finite_rates_raise(self) -> None:
        for bad in (0.0, -1.0, math.inf, math.nan, True, "1", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                TokenBucket(rate=bad, capacity=1.0)
            with self.assertRaises(ValueError, msg=repr(bad)):
                SlidingWindowCounter(limit=bad, window_s=1.0)

    def test_non_positive_capacity_or_window_raises(self) -> None:
        for bad in (0.0, -2.0, math.inf):
            with self.assertRaises(ValueError, msg=repr(bad)):
                TokenBucket(rate=1.0, capacity=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_initial_tokens_raise(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2.0, initial_tokens=-0.5)

    def test_invalid_timestamp_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        for bad in (math.nan, math.inf, "0.0", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                bucket.try_acquire(bad)

    def test_cost_larger_than_capacity_raises(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=3.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(0.0, cost=0.0)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.1, 0.1, 0.5, 2.0, 2.0, 2.0]
        first = simulate_trace(TokenBucket(rate=0.3, capacity=2.0), trace)
        second = simulate_trace(TokenBucket(rate=0.3, capacity=2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
