import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d25o3_012 import (
    Decision,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)

BAD_NUMBERS = (math.nan, math.inf, -math.inf, "1", None, True, 10**400)


def allowed(report) -> list[bool]:
    return [decision.allowed for decision in report.decisions]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        report = simulate_trace(TokenBucket(rate=2, capacity=3), [0.0] * 5)
        self.assertEqual(allowed(report), [True, True, True, False, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0, 0.0, 0.0, 0.5, 0.5])

    def test_starts_full_whatever_the_first_timestamp(self) -> None:
        for start in (-5.0, 0.0, 1.7e9):
            report = simulate_trace(TokenBucket(1, 2), [start] * 3)
            self.assertEqual(allowed(report), [True, True, False])

    def test_refill_is_exact_over_long_traces(self) -> None:
        # With plain float arithmetic some of these refills fall short of 1.
        report = simulate_trace(TokenBucket(10, 1), [i / 10 for i in range(5000)])
        self.assertEqual(report.rejected, 0)
        self.assertEqual({d.remaining for d in report.decisions}, {0.0})

    def test_partial_refill_accumulates_across_denials(self) -> None:
        report = simulate_trace(TokenBucket(1, 1), [0.0, 0.25, 0.75, 1.0])
        self.assertEqual(allowed(report), [True, False, False, True])
        self.assertEqual([d.remaining for d in report.decisions], [0.0, 0.25, 0.75, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0, 0.75, 0.25, 0.0])

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(5, 2.5)
        self.assertEqual(bucket.check(0.0).remaining, 1.5)
        self.assertEqual(bucket.check(1000.0).remaining, 1.5)

    def test_unrepresentable_retry_is_infinite(self) -> None:
        report = simulate_trace(TokenBucket(5e-324, 1), [0.0, 0.0])
        self.assertEqual(report.decisions[1].retry_after_s, math.inf)

    def test_rejects_invalid_parameters(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -1, -0.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(bad, 1)
                with self.assertRaises(ValueError):
                    TokenBucket(1, bad)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            TokenBucket(1, 0.5)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_then_weighted_decay(self) -> None:
        limiter = SlidingWindowCounter(limit=4, window_s=10)
        report = simulate_trace(limiter, [0.0] * 5 + [10.0, 12.5, 12.5, 15.0])
        self.assertEqual(
            allowed(report), [True, True, True, True, False, False, True, False, True]
        )
        self.assertEqual(
            [d.remaining for d in report.decisions],
            [3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        # A full window frees one slot a quarter into the next window.
        self.assertEqual(report.decisions[4].retry_after_s, 12.5)
        self.assertEqual(report.decisions[5].retry_after_s, 2.5)
        self.assertEqual(report.decisions[7].retry_after_s, 2.5)

    def test_idle_gap_clears_usage(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        report = simulate_trace(limiter, [0.5, 0.5, 2.0, 2.0])
        self.assertEqual(report.rejected, 0)

    def test_limit_of_one_waits_out_the_next_window(self) -> None:
        limiter = SlidingWindowCounter(1, 10)
        report = simulate_trace(limiter, [3.0, 4.0, 14.0, 20.0])
        self.assertEqual(allowed(report), [True, False, False, True])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0, 16.0, 6.0, 0.0])

    def test_decimal_window_boundaries_are_exact(self) -> None:
        # 0.3 // 0.1 is 2.0 in float arithmetic, but 0.3 starts window 3.
        report = simulate_trace(SlidingWindowCounter(1, 0.1), [0.1, 0.3])
        self.assertEqual(allowed(report), [True, True])

    def test_rejects_invalid_parameters(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(bad, 1)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(1, bad)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(2.0, 1)


class TestSimulateTrace(unittest.TestCase):
    def limiters(self) -> list:
        return [
            TokenBucket(3, 4),
            TokenBucket(0.7, 2.5),
            SlidingWindowCounter(5, 1.5),
            SlidingWindowCounter(3, 0.7),
        ]

    def test_aggregate_stats(self) -> None:
        report = simulate_trace(TokenBucket(1, 2), [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 9.0, 9.0])
        self.assertEqual(
            allowed(report), [True, True, False, False, True, False, True, True]
        )
        self.assertEqual((report.total, report.allowed, report.rejected), (8, 5, 3))
        self.assertEqual(report.rejection_rate, 0.375)
        self.assertEqual(report.max_consecutive_rejections, 2)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        for limiter in self.limiters():
            report = simulate_trace(limiter, [])
            self.assertEqual((report.decisions, report.total, report.rejected), ((), 0, 0))
            self.assertEqual((report.rejection_rate, report.max_retry_after_s), (0.0, 0.0))

    def test_retry_after_is_sufficient_and_not_excessive(self) -> None:
        rng = random.Random(12)
        for start in (0.0, 1.7e9):
            for limiter in self.limiters():
                now, denials = start, 0
                for _ in range(300):
                    now = round(now + rng.choice((0.0, 0.0, 0.0, 0.013, 0.4, 1.1)), 3)
                    decision = limiter.check(now)
                    if decision.allowed:
                        self.assertEqual(decision.retry_after_s, 0.0)
                        continue
                    denials += 1
                    retry = decision.retry_after_s
                    self.assertGreater(retry, 0.0)
                    self.assertTrue(copy.deepcopy(limiter).check(now + retry).allowed)
                    self.assertFalse(copy.deepcopy(limiter).check(now + retry * 0.9).allowed)
                self.assertGreater(denials, 0)

    def test_deterministic_without_a_clock(self) -> None:
        trace = [0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 2.0]
        with (
            mock.patch("time.time", side_effect=AssertionError),
            mock.patch("time.monotonic", side_effect=AssertionError),
            mock.patch("time.perf_counter", side_effect=AssertionError),
        ):
            for limiter in self.limiters():
                first = simulate_trace(limiter, trace)
                limiter.reset()
                self.assertEqual(simulate_trace(limiter, trace), first)

    def test_state_carries_over_between_traces(self) -> None:
        for whole, split in zip(self.limiters(), self.limiters()):
            expected = simulate_trace(whole, [0.0] * 6 + [1.0] * 3).decisions
            parts = simulate_trace(split, [0.0] * 6).decisions
            parts += simulate_trace(split, [1.0] * 3).decisions
            self.assertEqual(parts, expected)

    def test_invalid_trace_fails_without_changing_state(self) -> None:
        for bad_trace in ([1.0, 2.0, 1.5], *([1.0, bad] for bad in BAD_NUMBERS), "12", None, 3):
            for limiter in self.limiters():
                with self.subTest(trace=bad_trace, limiter=type(limiter).__name__):
                    with self.assertRaises(ValueError):
                        simulate_trace(limiter, bad_trace)
                    self.assertIsNone(limiter.last_timestamp)

    def test_check_rejects_time_going_backwards(self) -> None:
        for limiter in self.limiters():
            limiter.check(5.0)
            before = copy.deepcopy(limiter)
            with self.assertRaisesRegex(ValueError, "non-decreasing"):
                limiter.check(4.9)
            with self.assertRaisesRegex(ValueError, "non-decreasing"):
                simulate_trace(limiter, [4.9])
            self.assertEqual(limiter.check(5.0), before.check(5.0))

    def test_rejects_unknown_limiter(self) -> None:
        with self.assertRaises(TypeError):
            simulate_trace(object(), [0.0])

    def test_to_dict_is_json_ready(self) -> None:
        report = simulate_trace(TokenBucket(2, 1), [0, 0])
        self.assertEqual(report.decisions[1], Decision(0.0, False, 0.5, 0.0))
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "decisions": [
                    {"timestamp": 0.0, "allowed": True, "retry_after_s": 0.0, "remaining": 0.0},
                    {"timestamp": 0.0, "allowed": False, "retry_after_s": 0.5, "remaining": 0.0},
                ],
                "total": 2,
                "allowed": 1,
                "rejected": 1,
                "rejection_rate": 0.5,
                "max_consecutive_rejections": 1,
                "max_retry_after_s": 0.5,
            },
        )


if __name__ == "__main__":
    unittest.main()
