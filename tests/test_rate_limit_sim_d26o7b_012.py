import math
import unittest

from repo_ready.rate_limit_sim_d26o7b_012 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, start=0.0)
        decisions = [bucket.request(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3, start=0.0)
        self.assertEqual(bucket.request(0.0).remaining, 2.0)
        self.assertEqual(bucket.request(0.0).remaining, 1.0)
        self.assertEqual(bucket.request(0.0).remaining, 0.0)

    def test_bucket_does_not_exceed_capacity_after_idle(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2, start=0.0)
        bucket.request(0.0)
        decision = bucket.request(1000.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)

    def test_window_absorbs_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        allowed = [window.request(100.0).allowed for _ in range(5)]
        self.assertEqual(allowed, [True] * 4 + [False])

    def test_window_previous_window_weighs_into_estimate(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=1.0)
        for t in (0.0, 0.1, 0.2, 0.3):
            self.assertTrue(window.request(t).allowed)
        # At t=1.0 the previous window still weighs 4 (no overlap left), so the
        # estimate is 4 and the request is denied.
        self.assertFalse(window.request(1.0).allowed)
        # Halfway into the next window the previous count weighs 4 * 0.5 = 2,
        # so two more requests fit (2 + 0 + 1 and 2 + 1 + 1 <= 4), a third does not.
        self.assertTrue(window.request(1.5).allowed)
        self.assertTrue(window.request(1.5).allowed)
        self.assertFalse(window.request(1.5).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_tenth_give_one_token(self) -> None:
        bucket = TokenBucket(rate=10.0, capacity=1, start=0.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(0.0).allowed)
        self.assertTrue(bucket.request(1.0).allowed)

    def test_refill_in_tenths_accumulates_exactly(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10, start=0.0)
        for _ in range(10):
            bucket.request(0.0)
        ticks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        decisions = [bucket.request(t) for t in ticks]
        self.assertEqual([d.allowed for d in decisions], [False] * 9 + [True])

    def test_rate_point_three_refills_exactly(self) -> None:
        bucket = TokenBucket(rate=0.3, capacity=1, start=0.0)
        self.assertTrue(bucket.request(0.0).allowed)
        self.assertFalse(bucket.request(3.3333333333333).allowed)
        self.assertTrue(bucket.request(3.3333333333333335).allowed)

    def test_retry_after_is_never_zero_when_denied(self) -> None:
        bucket = TokenBucket(rate=1000.0, capacity=1, start=0.0)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertFalse(decision.allowed)
        self.assertGreater(decision.retry_after_s, 0.0)

    def test_large_timestamps_keep_precision(self) -> None:
        base = 1.7e9
        bucket = TokenBucket(rate=0.3, capacity=1, start=base)
        self.assertTrue(bucket.request(base).allowed)
        denied = bucket.request(base + 0.5)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.request(base + 0.5 + denied.retry_after_s).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_retry_after_matches_deficit_over_rate(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=1, start=0.0)
        bucket.request(0.0)
        decision = bucket.request(0.0)
        self.assertAlmostEqual(decision.retry_after_s, 2.0, places=12)

    def test_request_after_exact_retry_is_admitted_bucket(self) -> None:
        for rate in (0.3, 1.1, 0.7, 3.0):
            with self.subTest(rate=rate):
                bucket = TokenBucket(rate=rate, capacity=1, start=0.0)
                bucket.request(0.0)
                denied = bucket.request(0.0)
                self.assertFalse(denied.allowed)
                self.assertTrue(bucket.request(0.0 + denied.retry_after_s).allowed)

    def test_request_after_exact_retry_is_admitted_at_large_timestamp(self) -> None:
        for rate in (0.3, 1.1):
            with self.subTest(rate=rate):
                start = 1e9 + 0.25
                bucket = TokenBucket(rate=rate, capacity=1, start=start)
                bucket.request(start)
                denied = bucket.request(start + 0.01)
                self.assertFalse(denied.allowed)
                self.assertTrue(
                    bucket.request(start + 0.01 + denied.retry_after_s).allowed
                )

    def test_window_retry_after_admits_exactly(self) -> None:
        window = SlidingWindowCounter(limit=3, window_s=1.0)
        for t in (0.0, 0.1, 0.2):
            window.request(t)
        denied = window.request(0.3)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.request(0.3 + denied.retry_after_s).allowed)

    def test_window_retry_after_rolls_into_next_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.request(0.0)
        window.request(0.5)
        denied = window.request(0.6)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.request(0.6 + denied.retry_after_s).allowed)

    def test_allowed_request_has_zero_retry_after(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, start=0.0)
        self.assertEqual(bucket.request(0.0).retry_after_s, 0.0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0]
        result = simulate(TokenBucket(rate=1.0, capacity=2, start=0.0), trace)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, True])
        self.assertEqual(result.stats.total, 6)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 2)
        self.assertAlmostEqual(result.stats.rejection_rate, 2 / 6)
        self.assertGreater(result.stats.max_retry_after_s, 0.0)

    def test_empty_trace_has_zero_rejection_rate(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)
        self.assertEqual(result.decisions, ())

    def test_simulate_window_trace(self) -> None:
        result = simulate(SlidingWindowCounter(limit=2, window_s=1.0),
                          [0.0, 0.1, 0.2, 0.5, 1.0, 1.5])
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, False, True])
        self.assertEqual(result.stats.denied, 3)

    def test_simulate_is_deterministic(self) -> None:
        trace = [0.0, 0.05, 0.05, 0.3, 0.31, 1.0]
        first = simulate(TokenBucket(rate=2.0, capacity=2), trace)
        second = simulate(TokenBucket(rate=2.0, capacity=2), trace)
        self.assertEqual(first.decisions, second.decisions)
        self.assertEqual(first.stats, second.stats)


class TestMonotonicTraces(unittest.TestCase):
    def test_decreasing_timestamp_rejected_bucket(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1, start=0.0)
        bucket.request(5.0)
        with self.assertRaises(ValueError):
            bucket.request(4.0)

    def test_decreasing_timestamp_rejected_window(self) -> None:
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        window.request(5.0)
        with self.assertRaises(ValueError):
            window.request(4.9)

    def test_simulate_rejects_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=5), [0.0, 2.0, 1.0])

    def test_simulate_rejects_non_finite_timestamp(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(TokenBucket(rate=1.0, capacity=5), [0.0, bad])

    def test_equal_timestamps_are_allowed(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=3), [1.0, 1.0, 1.0])
        self.assertEqual(result.stats.allowed, 3)


class TestInvalidParameters(unittest.TestCase):
    def test_rate_must_be_positive(self) -> None:
        for rate in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=rate, capacity=1)

    def test_capacity_must_be_positive(self) -> None:
        for capacity in (0, -2.0, math.nan):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=capacity)

    def test_capacity_below_one_token_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_bool_and_string_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=True, capacity=1)
        with self.assertRaises(ValueError):
            TokenBucket(rate="1.0", capacity=1)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)

    def test_window_limit_must_be_positive_integer(self) -> None:
        for limit in (0, -1, 1.5):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_size_must_be_positive(self) -> None:
        for window_s in (0.0, -1.0, math.inf):
            with self.subTest(window_s=window_s):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_finite_start_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=1, start=math.nan)


if __name__ == "__main__":
    unittest.main()
