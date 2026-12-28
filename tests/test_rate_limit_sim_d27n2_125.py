import math
import unittest

from repo_ready.rate_limit_sim_d27n2_125 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorbed_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate=2, capacity=3), [0.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])

    def test_retry_after_is_time_to_next_token(self) -> None:
        bucket = TokenBucket(rate=4, capacity=1)
        self.assertTrue(bucket.allow(0.0).allowed)
        denied = bucket.allow(0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.15)
        self.assertTrue(bucket.allow(0.1 + denied.retry_after_s).allowed)

    def test_refill_precision_over_many_small_steps(self) -> None:
        # (0.3 - 0.2) * 10 is just below 1.0 in floats; it must still refill a token.
        bucket = TokenBucket(rate=10, capacity=1)
        times = [round(i * 0.1, 10) for i in range(50)]
        self.assertTrue(all(bucket.allow(t).allowed for t in times))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=1, capacity=2)
        bucket.allow(0.0)
        self.assertEqual(bucket.allow(1000.0).remaining, 1.0)

    def test_partial_refill_reported_as_remaining(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        bucket.allow(0.0)
        denied = bucket.allow(0.25)
        self.assertEqual(denied, Decision(0.25, False, 0.75, 0.25))


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_limited_within_window(self) -> None:
        report = simulate(SlidingWindowCounter(limit=3, window_s=10), [1.0] * 4)
        self.assertEqual([d.allowed for d in report.decisions], [True, True, True, False])
        self.assertEqual(report.decisions[2].remaining, 0.0)

    def test_retry_after_waits_for_previous_window_to_decay(self) -> None:
        counter = SlidingWindowCounter(limit=2, window_s=10)
        counter.allow(0.0)
        counter.allow(0.0)
        denied = counter.allow(0.0)
        # At t=15 the previous window weighs 2 * 0.5 = 1, leaving room for one.
        self.assertEqual(denied.retry_after_s, 15.0)
        self.assertFalse(counter.allow(14.9).allowed)
        self.assertTrue(counter.allow(15.0).allowed)

    def test_retry_after_within_current_window(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        for t in (5.0, 5.0, 10.0, 10.0):
            self.assertTrue(counter.allow(t).allowed)
        # estimate = 2 * (1 - e/10) + 2; room for one more once e >= 5.
        denied = counter.allow(12.0)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 3.0)
        self.assertTrue(counter.allow(15.0).allowed)

    def test_idle_gap_resets_counts(self) -> None:
        counter = SlidingWindowCounter(limit=1, window_s=5)
        counter.allow(0.0)
        decision = counter.allow(100.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)


class TestSimulate(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        report = simulate(TokenBucket(rate=1, capacity=2), [0, 0, 0, 0, 2.5])
        self.assertEqual((report.total, report.allowed, report.rejected), (5, 3, 2))
        self.assertAlmostEqual(report.rejection_rate, 0.4)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(limit=1, window_s=1), [])
        self.assertEqual((report.decisions, report.total, report.rejection_rate), ((), 0, 0.0))

    def test_deterministic(self) -> None:
        trace = [0, 0.1, 0.1, 0.4, 0.9, 1.0, 1.0, 1.7]
        first = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        second = simulate(SlidingWindowCounter(limit=3, window_s=1), trace)
        self.assertEqual(first, second)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for bad in (0, -1, math.inf, math.nan, True, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(rate=bad, capacity=1)
                with self.assertRaises(ValueError):
                    TokenBucket(rate=1, capacity=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=bad, window_s=1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(limit=1, window_s=bad)

    def test_fractional_capacity_below_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(rate=1, capacity=0.5)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(limit=0.5, window_s=1)

    def test_non_monotonic_trace_rejected_before_any_request(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        with self.assertRaises(ValueError):
            simulate(bucket, [0.0, 2.0, 1.0])
        self.assertTrue(bucket.allow(0.0).allowed)

    def test_non_finite_timestamps_rejected(self) -> None:
        for bad in (math.nan, math.inf, "0", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    simulate(SlidingWindowCounter(limit=1, window_s=1), [bad])

    def test_allow_rejects_time_going_backwards(self) -> None:
        for limiter in (TokenBucket(rate=1, capacity=1), SlidingWindowCounter(limit=1, window_s=1)):
            with self.subTest(limiter=type(limiter).__name__):
                limiter.allow(5.0)
                with self.assertRaises(ValueError):
                    limiter.allow(4.0)


if __name__ == "__main__":
    unittest.main()
