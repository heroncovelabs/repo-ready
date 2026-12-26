import time
import unittest

from repo_ready.rate_limit_sim_d26o7b_124 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestBurstAbsorption(unittest.TestCase):
    def test_bucket_absorbs_burst_up_to_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5)
        decisions = [bucket.allow(0.0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])

    def test_bucket_burst_then_refill_after_gap(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=3)
        for _ in range(3):
            self.assertTrue(bucket.allow(0.0).allowed)
        self.assertFalse(bucket.allow(0.0).allowed)
        # 2 tokens/s for 1 s refills 2 tokens, capped at capacity.
        self.assertTrue(bucket.allow(1.0).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)
        self.assertFalse(bucket.allow(1.0).allowed)

    def test_sliding_window_absorbs_burst_up_to_limit(self) -> None:
        window = SlidingWindowCounter(limit=4, window_s=10.0)
        decisions = [window.allow(0.0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])

    def test_sliding_window_weights_previous_window(self) -> None:
        window = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            self.assertTrue(window.allow(0.0).allowed)
        # Halfway into the next window, 10 * 0.5 = 5 still overlap: 5 + 1 <= 10.
        for _ in range(5):
            self.assertTrue(window.allow(15.0).allowed)
        self.assertFalse(window.allow(15.0).allowed)


class TestRefillPrecision(unittest.TestCase):
    def test_ten_refills_of_0_1_give_one_whole_token(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=10, start=0.0, initial_tokens=0.0)
        for k in range(1, 10):
            self.assertFalse(bucket.allow(k * 0.1).allowed)
        decision = bucket.allow(10 * 0.1)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_partial_refill_is_not_rounded_up(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5, start=0.0, initial_tokens=0.0)
        self.assertFalse(bucket.allow(0.9999).allowed)
        self.assertTrue(bucket.allow(1.0).allowed)


class TestRetryAfter(unittest.TestCase):
    def test_denied_request_never_gets_zero_retry(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_s, 0.0)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)

    def test_retry_after_is_admitted_exactly_at_rates_and_timestamps(self) -> None:
        rates = [0.3, 1.1, 0.7, 3.0, 1e-3]
        starts = [0.0, 1e9 + 0.1, 1e12 + 0.7, 1e15 + 0.3]
        for rate in rates:
            for start in starts:
                with self.subTest(rate=rate, start=start):
                    bucket = TokenBucket(rate=rate, capacity=1, start=start, initial_tokens=0.0)
                    denied = bucket.allow(start)
                    self.assertFalse(denied.allowed)
                    self.assertGreater(denied.retry_after_s, 0.0)
                    self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)

    def test_sliding_window_retry_after_is_admitted(self) -> None:
        for start in [0.0, 1e9 + 0.1, 1e15 + 0.3]:
            with self.subTest(start=start):
                window = SlidingWindowCounter(limit=3, window_s=1.1, start=start)
                for _ in range(3):
                    self.assertTrue(window.allow(start).allowed)
                denied = window.allow(start + 0.2)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after_s, 0.0)
                self.assertTrue(window.allow(start + 0.2 + denied.retry_after_s).allowed)

    def test_sliding_window_retry_after_when_current_window_saturated(self) -> None:
        window = SlidingWindowCounter(limit=2, window_s=1.0)
        self.assertTrue(window.allow(0.0).allowed)
        self.assertTrue(window.allow(0.0).allowed)
        denied = window.allow(0.0)
        self.assertFalse(denied.allowed)
        # Previous window holds 2 admits; estimate 2 * (1 - share) + 1 <= 2
        # needs share >= 0.5, so the earliest admission is at 1.5 s.
        self.assertAlmostEqual(denied.retry_after_s, 1.5)
        self.assertTrue(window.allow(denied.retry_after_s).allowed)


class TestDecisionsAndStats(unittest.TestCase):
    def test_remaining_tokens_reported(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3)
        self.assertEqual(bucket.allow(0.0).remaining, 2.0)
        self.assertEqual(bucket.allow(0.0).remaining, 1.0)
        self.assertEqual(bucket.allow(0.0).remaining, 0.0)
        denied = bucket.allow(0.0)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_simulate_aggregates_rejections(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        trace = [0.0, 0.0, 0.0, 0.5, 2.0, 2.0]
        result = simulate(bucket, trace)
        self.assertEqual(result.total, 6)
        self.assertEqual(result.allowed, 4)
        self.assertEqual(result.rejected, 2)
        self.assertAlmostEqual(result.rejection_rate, 2 / 6)
        self.assertEqual([d.allowed for d in result.decisions],
                         [True, True, False, False, True, True])

    def test_simulate_empty_trace(self) -> None:
        result = simulate(TokenBucket(rate=1.0, capacity=1), [])
        self.assertEqual((result.total, result.allowed, result.rejected), (0, 0, 0))
        self.assertEqual(result.rejection_rate, 0.0)

    def test_simulate_sliding_window_bursty_trace(self) -> None:
        window = SlidingWindowCounter(limit=5, window_s=1.0)
        # At t=1.0 the whole previous window (5) still overlaps, so the second
        # burst is denied until its share decays; the burst at t=2.0 is fresh.
        result = simulate(window, [0.0] * 8 + [1.0] * 4 + [2.0] * 8)
        self.assertEqual(result.allowed, 5 + 0 + 5)
        self.assertEqual(result.rejected, 3 + 4 + 3)


class TestInvalidParameters(unittest.TestCase):
    def test_bucket_rejects_non_positive_rate(self) -> None:
        for rate in [0, 0.0, -1.0, float("nan"), float("inf"), True, "1"]:
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                TokenBucket(rate=rate, capacity=1)

    def test_bucket_rejects_non_positive_capacity(self) -> None:
        for capacity in [0, -2.0, float("nan"), float("inf")]:
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TokenBucket(rate=1.0, capacity=capacity)

    def test_bucket_rejects_capacity_below_one_token(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=0.5)

    def test_bucket_rejects_bad_initial_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=3.0)
        with self.assertRaises(ValueError):
            TokenBucket(rate=1.0, capacity=2, initial_tokens=-0.5)

    def test_window_rejects_bad_limit_and_window(self) -> None:
        for limit in [0, -1, 1.5, True]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=limit, window_s=1.0)
        for window_s in [0, -1.0, float("nan"), float("inf")]:
            with self.subTest(window_s=window_s), self.assertRaises(ValueError):
                SlidingWindowCounter(limit=1, window_s=window_s)

    def test_non_finite_timestamp_rejected(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1)
        for ts in [float("nan"), float("inf"), float("-inf"), None, "0.0"]:
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                bucket.allow(ts)
        window = SlidingWindowCounter(limit=1, window_s=1.0)
        with self.assertRaises(ValueError):
            window.allow(float("nan"))

    def test_decreasing_timestamp_rejected_without_state_change(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        bucket.allow(5.0)
        with self.assertRaises(ValueError):
            bucket.allow(4.0)
        self.assertTrue(bucket.allow(5.0).allowed)

    def test_simulate_rejects_non_monotonic_trace_before_running(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=2)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 1.0, 0.5])
        # Limiter was not mutated by the invalid trace.
        self.assertTrue(bucket.allow(0.0).allowed)
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_simulate_rejects_non_finite_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(rate=1.0, capacity=1), [0.0, float("nan")])


class TestNoWallClock(unittest.TestCase):
    def test_limiters_do_not_read_wall_clock(self) -> None:
        def forbidden(*_args: object, **_kwargs: object) -> float:
            raise AssertionError("wall clock must not be read")

        saved = (time.time, time.monotonic, time.perf_counter, time.time_ns)
        time.time = time.monotonic = time.perf_counter = forbidden
        time.time_ns = forbidden
        try:
            bucket = TokenBucket(rate=1.0, capacity=1)
            bucket.allow(0.0)
            bucket.allow(1.0)
            window = SlidingWindowCounter(limit=1, window_s=1.0)
            window.allow(0.0)
            window.allow(1.0)
        finally:
            time.time, time.monotonic, time.perf_counter, time.time_ns = saved

    def test_module_has_no_clock_or_random_imports(self) -> None:
        import repo_ready.rate_limit_sim_d26o7b_124 as mod

        for name in ["time", "random", "datetime"]:
            self.assertFalse(hasattr(mod, name), name)

if __name__ == "__main__":
    unittest.main()
