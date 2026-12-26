import unittest

from repo_ready.rate_limit_sim_d26o7b_175 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=5.0)
        decisions = [bucket.try_acquire(0.0) for _ in range(7)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False] * 2)

    def test_bucket_remaining_reports_tokens_after_each_request(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        remaining = [bucket.try_acquire(0.0).remaining for _ in range(3)]
        self.assertEqual(remaining, [2.0, 1.0, 0.0])

    def test_window_absorbs_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [window.try_acquire(1.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False] * 2)

    def test_window_previous_window_weight_decays_linearly(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            self.assertTrue(window.try_acquire(0.0).allowed)
        # At the start of the next window the previous count weighs 1.0.
        self.assertFalse(window.try_acquire(1.0).allowed)
        # Halfway in, the previous count weighs 0.5: estimate 5 + 0 < 10.
        self.assertTrue(window.try_acquire(1.5).allowed)
        # Window after next: previous window carries 1 request, weight 1.0.
        decision = window.try_acquire(2.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 8.0)

    def test_window_sliding_estimate_admits_partial_overlap(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            window.try_acquire(0.0)
        # estimate at t=1.5 is 10 * 0.5 = 5, so 5 more requests fit.
        admitted = [window.try_acquire(1.5).allowed for _ in range(6)]
        self.assertEqual(admitted, [True] * 5 + [False])


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_a_tenth_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertFalse(bucket.try_acquire(0.0).allowed)
        # Ten refills of 0.1 tokens each (0.1 s at rate 1.0) must sum to one.
        t = 0.0
        for _ in range(10):
            t += 0.1
        self.assertTrue(bucket.try_acquire(t).allowed)

    def test_refill_rate_0_3_accumulates_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(1.0 / 0.3).allowed)

    def test_refill_rate_1_1_accumulates_exactly(self) -> None:
        bucket = TokenBucket(rate_per_s=1.1, capacity=2.0)
        bucket.try_acquire(0.0)
        bucket.try_acquire(0.0)
        self.assertTrue(bucket.try_acquire(1.0 / 1.1).allowed)

    def test_refill_precision_at_large_timestamps(self) -> None:
        base = 1.7e9
        bucket = TokenBucket(rate_per_s=0.3, capacity=1.0)
        self.assertTrue(bucket.try_acquire(base).allowed)
        now = base + 0.5
        denied = bucket.try_acquire(now)
        self.assertFalse(denied.allowed)
        self.assertTrue(bucket.try_acquire(now + denied.retry_after_s).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        bucket.try_acquire(0.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 1.0)
        self.assertEqual(bucket.try_acquire(1000.0).remaining, 0.0)
        self.assertFalse(bucket.try_acquire(1000.0).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_waits_zero_seconds(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(0.0)
        denied = bucket.try_acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_retry_after_is_admitted_exactly_for_bucket(self) -> None:
        for rate in (0.3, 1.1, 2.7, 1.0 / 3.0):
            for now in (0.0, 12.345, 1.7e9):
                bucket = TokenBucket(rate_per_s=rate, capacity=1.0)
                bucket.try_acquire(now)
                denied = bucket.try_acquire(now)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retried = bucket.try_acquire(now + denied.retry_after_s)
                self.assertTrue(retried.allowed, (rate, now))

    def test_retry_after_is_admitted_exactly_for_window(self) -> None:
        for limit, window_s in ((3, 0.3), (5, 1.1), (2, 7.0)):
            for now in (0.0, 0.2, 1.7e9):
                window = SlidingWindowCounter(limit=limit, window_s=window_s)
                for _ in range(limit):
                    self.assertTrue(window.try_acquire(now).allowed)
                denied = window.try_acquire(now)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                retried = window.try_acquire(now + denied.retry_after_s)
                self.assertTrue(retried.allowed, (limit, window_s, now))

    def test_window_retry_after_crosses_into_next_window(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(0.0)
        window.try_acquire(0.0)
        denied = window.try_acquire(0.5)
        self.assertFalse(denied.allowed)
        # Estimate at 0.5 is 2 * 0.5 = 1.0 + 0 > 1 - eps is false only once the
        # previous window has decayed to 1 request, i.e. at t = 1.5.
        self.assertAlmostEqual(denied.retry_after_s, 1.0, places=6)
        self.assertTrue(window.try_acquire(0.5 + denied.retry_after_s).allowed)

    def test_window_retry_after_when_current_window_saturated(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        window.try_acquire(0.0)
        window.try_acquire(1.0)
        denied = window.try_acquire(1.2)
        self.assertFalse(denied.allowed)
        # Current window (1.0-2.0) holds 1 request, previous holds 1; the
        # estimate only drops enough once the window advances to 2.0.
        self.assertAlmostEqual(denied.retry_after_s, 0.8, places=6)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertTrue(window.try_acquire(1.2 + denied.retry_after_s).allowed)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=repr(rate)):
                TokenBucket(rate_per_s=rate, capacity=1.0)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in (0.0, -2.0, float("nan")):
            with self.assertRaises(ValueError, msg=repr(capacity)):
                TokenBucket(rate_per_s=1.0, capacity=capacity)

    def test_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=1.0, capacity=0.5)

    def test_window_rejects_non_positive_limit(self) -> None:
        for limit in (0, -3):
            with self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)

    def test_window_rejects_non_integer_limit(self) -> None:
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=2.5, window_s=1.0)  # type: ignore[arg-type]

    def test_window_rejects_non_positive_window(self) -> None:
        for window_s in (0.0, -1.0, float("inf")):
            with self.assertRaises(ValueError, msg=repr(window_s)):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_bool_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate_per_s=True, capacity=1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=True, window_s=1.0)  # type: ignore[arg-type]

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        for ts in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                bucket.try_acquire(ts)

    def test_bucket_rejects_backwards_timestamp(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=1.0)
        bucket.try_acquire(5.0)
        with self.assertRaises(ValueError):
            bucket.try_acquire(4.0)

    def test_window_rejects_backwards_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        window.try_acquire(5.0)
        with self.assertRaises(ValueError):
            window.try_acquire(4.9)

    def test_trace_rejects_non_monotonic_input_without_side_effects(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=2.0)
        with self.assertRaises(ValueError):
            simulate_trace(bucket, [0.0, 1.0, 0.5])
        # Nothing was consumed because the trace was rejected up front.
        self.assertTrue(bucket.try_acquire(0.0).allowed)
        self.assertTrue(bucket.try_acquire(0.0).allowed)

    def test_trace_rejects_non_finite_timestamp(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        with self.assertRaises(ValueError):
            simulate_trace(window, [0.0, float("nan")])


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        bucket = TokenBucket(rate_per_s=1.0, capacity=3.0)
        trace = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        result = simulate_trace(bucket, trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, False],
        )
        self.assertEqual(result.stats.total, 7)
        self.assertEqual(result.stats.allowed, 4)
        self.assertEqual(result.stats.denied, 3)
        self.assertAlmostEqual(result.stats.rejection_rate, 3 / 7)
        for d in result.decisions:
            if not d.allowed:
                self.assertGreater(d.retry_after_s, 0.0)
            else:
                self.assertEqual(d.retry_after_s, 0.0)

    def test_empty_trace(self) -> None:
        result = simulate_trace(TokenBucket(rate_per_s=1.0, capacity=1.0), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats.total, 0)
        self.assertEqual(result.stats.rejection_rate, 0.0)

    def test_window_trace_stats(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        result = simulate_trace(window, [0.0, 0.1, 0.2, 1.5])
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, True]
        )
        self.assertEqual(result.stats.allowed, 3)
        self.assertEqual(result.stats.denied, 1)

    def test_simulation_is_deterministic(self) -> None:
        trace = [0.0, 0.05, 0.05, 0.3, 0.31, 0.9, 2.0]
        first = simulate_trace(TokenBucket(0.7, 2.0), trace)
        second = simulate_trace(TokenBucket(0.7, 2.0), trace)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
