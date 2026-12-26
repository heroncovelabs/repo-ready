import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_100 import (
    Decision,
    SimulationResult,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_token_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5)
        decisions = [bucket.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertIsInstance(decisions[0], Decision)
        self.assertEqual(decisions[4].remaining, 0.0)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        counter = SlidingWindowCounter(limit=5, window_s=1.0)
        decisions = [counter.try_acquire(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_refills_after_burst(self) -> None:
        bucket = TokenBucket(rate_per_s=2.0, capacity=2)
        for _ in range(2):
            self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.5).allowed)

    def test_previous_window_weighs_into_estimate(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(counter.try_acquire(0.0).allowed)
        # Halfway into the next window the previous 10 weigh 5.
        results = [counter.try_acquire(1.5).allowed for _ in range(6)]
        self.assertEqual(results, [True] * 5 + [False])

    def test_window_skip_resets_previous_count(self) -> None:
        counter = SlidingWindowCounter(limit=3, window_s=1.0)
        for _ in range(3):
            counter.try_acquire(0.0)
        decision = counter.try_acquire(5.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_a_tenth_give_one_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=10)
        for _ in range(10):
            self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)

    def test_just_before_one_token_is_denied(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.999)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_remaining_tokens_track_fractional_refill(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=4)
        for _ in range(4):
            bucket.try_acquire(0.0)
        decision = bucket.try_acquire(1.0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0.5)

    def test_tokens_never_exceed_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=10.0, capacity=3)
        decision = bucket.try_acquire(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2.0)

    def test_comeback_at_retry_after_is_admitted_for_awkward_rates(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.3):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate_per_s=rate, capacity=1)
                self.assertTrue(bucket.try_acquire(0.0).allowed)
                denied = bucket.try_acquire(0.0)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(bucket.try_acquire(0.0 + denied.retry_after_s).allowed)

    def test_comeback_at_retry_after_is_admitted_at_large_timestamps(self) -> None:
        for start in (1e9, 1.7e9 + 0.3, 123456789.1):
            for rate in (0.3, 1.1):
                with self.subTest(start=start, rate=rate):
                    bucket = TokenBucket(rate_per_s=rate, capacity=1, start_s=start)
                    self.assertTrue(bucket.try_acquire(start).allowed)
                    denied = bucket.try_acquire(start)
                    self.assertFalse(denied.allowed)
                    retry_at = start + denied.retry_after_s
                    self.assertTrue(bucket.try_acquire(retry_at).allowed)

    def test_sliding_window_comeback_at_retry_after_is_admitted(self) -> None:
        for start in (0.0, 1e9, 1.7e9 + 0.3):
            with self.subTest(start=start):
                counter = SlidingWindowCounter(limit=3, window_s=0.7, start_s=start)
                for _ in range(3):
                    self.assertTrue(counter.try_acquire(start).allowed)
                denied = counter.try_acquire(start)
                self.assertFalse(denied.allowed)
                self.assertTrue(counter.try_acquire(start + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        self.assertEqual(bucket.try_acquire(0.0).retry_after_s, 0.0)

    def test_denied_request_is_never_told_to_wait_zero(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)
        self.assertAlmostEqual(decision.retry_after_s, 1.0, places=12)

    def test_token_bucket_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate_per_s=0.5, capacity=2)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        decision = bucket.try_acquire(0.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5, places=12)

    def test_sliding_window_retry_after_matches_linear_decay(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            counter.try_acquire(0.0)
        for _ in range(5):
            self.assertTrue(counter.try_acquire(1.5).allowed)
        decision = counter.try_acquire(1.5)
        self.assertFalse(decision.allowed)
        # Estimate 10*(1-f)+5 must drop to 9, so f reaches 0.6 at t=1.6.
        self.assertAlmostEqual(decision.retry_after_s, 0.1, places=12)

    def test_sliding_window_retry_waits_for_next_window_when_needed(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        self.assertTrue(counter.try_acquire(0.0).allowed)
        decision = counter.try_acquire(0.5)
        self.assertFalse(decision.allowed)
        self.assertAlmostEqual(decision.retry_after_s, 1.5, places=12)
        self.assertTrue(counter.try_acquire(2.0).allowed)

    def test_denied_decision_does_not_consume_quota(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(0.0)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        self.assertFalse(bucket.try_acquire(0.5).allowed)
        self.assertTrue(bucket.try_acquire(1.0).allowed)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0]
        result = simulate(bucket, trace)
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.total, 7)
        self.assertEqual(result.allowed, 5)
        self.assertEqual(result.denied, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 7)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, True],
        )
        self.assertGreater(result.max_retry_after_s, 0.0)
        self.assertEqual(result.decisions[0].retry_after_s, 0.0)

    def test_empty_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=1, window_s=1.0), [])
        self.assertEqual((result.total, result.allowed, result.denied), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)
        self.assertEqual(result.max_retry_after_s, 0.0)

    def test_sliding_window_simulation(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate(counter, [0.0, 0.1, 0.2, 1.05, 1.5, 1.6])
        # At 1.05 the estimate is 2*0.95=1.9, so denied; at 1.5 it has decayed to 1.
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, False, True, False]
        )


class TestInvalidParameters(unittest.TestCase):
    def test_token_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_finite_rate(self) -> None:
        for rate in (math.nan, math.inf, -math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=rate, capacity=1)

    def test_token_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -2.0):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_token_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_sliding_window_rejects_bad_limit(self) -> None:
        for limit in (0, -1, 1.5, True, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_sliding_window_rejects_non_positive_window(self) -> None:
        for window in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(window=window), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window)

    def test_bool_rate_and_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=False)

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=1, start_s=math.nan)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=1, window_s=1.0, start_s=math.inf)


class TestMonotonicInputs(unittest.TestCase):
    def test_token_bucket_rejects_decreasing_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_sliding_window_rejects_decreasing_timestamp(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        counter.try_acquire(5.0)
        with self.assertRaises(ValueError):
            counter.try_acquire(4.0)

    def test_request_before_start_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1, start_s=10.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(9.0)

    def test_simulate_rejects_decreasing_trace_before_mutating(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate(counter, [0.0, 2.0, 1.0])
        self.assertTrue(counter.try_acquire(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1)
        for value in (math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket.try_acquire(value)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, math.nan])

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate(TokenBucket(rate_per_s=1.0, capacity=2), [1.0, 1.0, 1.0])
        self.assertEqual(result.allowed, 2)


if __name__ == "__main__":
    unittest.main()
