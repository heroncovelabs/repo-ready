import math
import unittest

from repo_ready.rate_limit_sim_d27n2_062 import (
    SlidingWindowCounter,
    TokenBucket,
    bursty_trace,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate=2.0, capacity=5.0), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4.0, 3.0, 2.0, 1.0, 0.0])
        self.assertEqual(report.allowed, 5)
        self.assertEqual(report.denied, 2)
        self.assertAlmostEqual(report.rejection_rate, 2 / 7)

    def test_retry_after_is_time_to_refill_missing_tokens(self) -> None:
        bucket = TokenBucket(rate=2.0, capacity=5.0)
        for _ in range(5):
            bucket.acquire(0.0)
        denied = bucket.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.5)
        partial = bucket.acquire(0.25, cost=2.0)
        self.assertFalse(partial.allowed)
        self.assertAlmostEqual(partial.retry_after_s, 0.75)
        self.assertTrue(bucket.acquire(1.0, cost=2.0).allowed)

    def test_refill_precision_with_fractional_rate(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1.0)
        self.assertTrue(bucket.acquire(0.0).allowed)
        for t in range(1, 10):
            decision = bucket.acquire(float(t))
            self.assertFalse(decision.allowed)
            self.assertAlmostEqual(decision.remaining, 0.1 * t)
            self.assertAlmostEqual(decision.retry_after_s, 10.0 - t)
        self.assertTrue(bucket.acquire(10.0).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=3.0)
        bucket.acquire(0.0)
        report = simulate(bucket, [100.0] * 4)
        self.assertEqual(report.allowed, 3)
        self.assertAlmostEqual(report.max_retry_after_s, 1.0)

    def test_bursty_trace_steady_state(self) -> None:
        trace = bursty_trace(burst_size=4, bursts=3, interval_s=1.0)
        report = simulate(TokenBucket(rate=2.0, capacity=4.0), trace)
        # First burst fully absorbed, later bursts limited to the refill.
        self.assertEqual(report.allowed, 4 + 2 + 2)
        self.assertEqual(report.denied, 4)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorbed_up_to_limit(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=1.0), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0])

    def test_retry_after_within_next_window(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=1.0)
        for _ in range(10):
            limiter.acquire(0.0)
        denied = limiter.acquire(0.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.1)
        self.assertFalse(limiter.acquire(1.05).allowed)
        self.assertTrue(limiter.acquire(1.1).allowed)

    def test_retry_after_waits_for_previous_window_to_slide_out(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=10.0)
        for _ in range(10):
            limiter.acquire(0.0)
        denied = limiter.acquire(10.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 1.0)
        allowed = limiter.acquire(11.0)
        self.assertTrue(allowed.allowed)
        self.assertAlmostEqual(allowed.remaining, 0.0)

    def test_weighted_estimate_refills_gradually(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=2.0)
        for _ in range(4):
            limiter.acquire(0.0)
        # Halfway into the next window half of the previous count remains.
        report = simulate(limiter, [3.0, 3.0, 3.0])
        self.assertEqual([d.allowed for d in report.decisions], [True, True, False])

    def test_counts_reset_after_idle_gap(self) -> None:
        limiter = SlidingWindowCounter(limit=2, window_s=1.0)
        simulate(limiter, [0.0, 0.0])
        report = simulate(limiter, [5.0, 5.0, 5.0])
        self.assertEqual(report.allowed, 2)
        self.assertEqual(report.denied, 1)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1.0, math.nan, math.inf, True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1.0)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1.0, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1.0)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_invalid_costs(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                for cost in (0.0, -1.0, 3.0, math.nan):
                    with self.assertRaises(ValueError):
                        limiter.acquire(0.0, cost=cost)

    def test_non_monotonic_timestamps_rejected(self) -> None:
        for limiter in (TokenBucket(1.0, 2.0), SlidingWindowCounter(2, 1.0)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.acquire(5.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(4.0)
                with self.assertRaises(ValueError):
                    limiter.acquire(math.nan)
                self.assertTrue(limiter.acquire(5.0).allowed)

    def test_non_monotonic_trace_leaves_limiter_untouched(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=1.0)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.acquire(0.0).allowed)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(1.0, 1.0), [])
        self.assertEqual((report.total, report.rejection_rate), (0, 0.0))

    def test_invalid_bursty_trace(self) -> None:
        for kwargs in (
            {"burst_size": 0, "bursts": 1, "interval_s": 1.0},
            {"burst_size": 1, "bursts": 1, "interval_s": 0.0},
            {"burst_size": 2, "bursts": 1, "interval_s": 1.0, "spacing_s": -0.1},
            {"burst_size": 3, "bursts": 2, "interval_s": 1.0, "spacing_s": 0.5},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    bursty_trace(**kwargs)

    def test_bursty_trace_layout(self) -> None:
        trace = bursty_trace(burst_size=2, bursts=2, interval_s=5.0, start=1.0, spacing_s=0.5)
        self.assertEqual(trace, [1.0, 1.5, 6.0, 6.5])


if __name__ == "__main__":
    unittest.main()
