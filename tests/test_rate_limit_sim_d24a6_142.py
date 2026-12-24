import json
import math
import unittest

from repo_ready.rate_limit_sim_d24a6_142 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        report = simulate_trace(TokenBucket(5, 1), [0.0] * 8)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 3)
        self.assertEqual([d.remaining for d in report.decisions[:5]], [4, 3, 2, 1, 0])
        self.assertEqual((report.total, report.allowed, report.rejected), (8, 5, 3))
        self.assertEqual(report.rejection_rate, 3 / 8)
        self.assertEqual(report.longest_rejection_streak, 3)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_refill_is_precise_over_many_small_steps(self) -> None:
        bucket = TokenBucket(1, 10)
        for step in range(1000):
            self.assertTrue(bucket.allow(step * 0.1).allowed, step)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(3, 2)
        bucket.allow(0.0, 3)
        self.assertEqual(bucket.allow(100.0).remaining, 2.0)

    def test_retry_after_accounts_for_partial_tokens_and_cost(self) -> None:
        bucket = TokenBucket(4, 2)
        bucket.allow(0.0, 4)
        denied = bucket.allow(0.25, 2)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 0.75)
        self.assertAlmostEqual(denied.remaining, 0.5)
        self.assertTrue(bucket.allow(0.25 + denied.retry_after_s, 2).allowed)

    def test_retry_after_is_sufficient_at_large_timestamps(self) -> None:
        bucket = TokenBucket(1, 7)
        start = 1_700_000_000.0
        bucket.allow(start)
        denied = bucket.allow(start)
        self.assertTrue(bucket.allow(start + denied.retry_after_s).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        report = simulate_trace(SlidingWindowCounter(3, 10), [1.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(report.decisions[2].remaining, 0.0)
        self.assertEqual((report.allowed_cost, report.rejected_cost), (3.0, 2.0))

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(10, 10)
        limiter.allow(5.0, 10)
        # 25% into the next window, 75% of the previous 10 units still count.
        decision = limiter.allow(12.5)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.remaining, 1.5)

    def test_idle_windows_reset_usage(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.allow(0.0, 2)
        self.assertEqual(limiter.allow(2.0, 2).remaining, 0.0)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(10, 10)
        limiter.allow(0.0, 10)
        denied = limiter.allow(11.0, 3)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after_s, 2.0)
        self.assertTrue(limiter.allow(11.0 + denied.retry_after_s, 3).allowed)

    def test_retry_after_spills_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10)
        limiter.allow(2.0, 4)
        denied = limiter.allow(3.0)
        # Next window starts at 10; a quarter of it frees one unit.
        self.assertAlmostEqual(denied.retry_after_s, 9.5)
        self.assertFalse(limiter.allow(12.4).allowed)
        self.assertTrue(limiter.allow(3.0 + denied.retry_after_s).allowed)


class TestSimulateTrace(unittest.TestCase):
    def test_empty_trace(self) -> None:
        report = simulate_trace(TokenBucket(1, 1), [])
        self.assertEqual((report.total, report.rejection_rate), (0, 0.0))

    def test_is_deterministic_and_json_serializable(self) -> None:
        trace = [0.0, (0.0, 2.0), 0.1, (0.5, 3), 4.0, 4.0]
        for build in (lambda: TokenBucket(3, 1.5), lambda: SlidingWindowCounter(3, 2)):
            with self.subTest(build().__class__.__name__):
                report = simulate_trace(build(), trace)
                self.assertEqual(report, simulate_trace(build(), iter(trace)))
                data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
                self.assertEqual(len(data["decisions"]), len(trace))

    def test_rejects_invalid_parameters(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "1", None, 10**400):
            for args in ((bad, 1), (1, bad)):
                for cls in (TokenBucket, SlidingWindowCounter):
                    with self.subTest(cls=cls.__name__, args=args), self.assertRaises(ValueError):
                        cls(*args)

    def test_rejects_invalid_requests(self) -> None:
        cases = [(math.nan, 1), (math.inf, 1), ("0", 1), (0, 0), (0, -1), (0, 3)]
        for cls in (TokenBucket, SlidingWindowCounter):
            for timestamp, cost in cases:
                with self.subTest(cls=cls.__name__, case=(timestamp, cost)):
                    with self.assertRaises(ValueError):
                        cls(2, 1).allow(timestamp, cost)

    def test_rejects_backwards_time(self) -> None:
        limiter = TokenBucket(2, 1)
        limiter.allow(5.0)
        with self.assertRaises(ValueError):
            limiter.allow(4.0)
        with self.assertRaises(ValueError):
            simulate_trace(limiter, [4.0])

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        for trace in ([0.0, 2.0, 1.0], [0.0, (1.0,)], [0.0, None], "012", 5):
            limiter = TokenBucket(1, 1)
            with self.subTest(trace=trace):
                with self.assertRaises(ValueError):
                    simulate_trace(limiter, trace)
                self.assertTrue(limiter.allow(0.0).allowed)


if __name__ == "__main__":
    unittest.main()
