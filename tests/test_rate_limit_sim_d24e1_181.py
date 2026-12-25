import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d24e1_181 import (
    Decision,
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)

INVALID_POSITIVE = (0, -1, -0.5, math.nan, math.inf, -math.inf, 10**400, True, "1", None)
INVALID_TIMESTAMPS = (math.nan, math.inf, -math.inf, 10**400, False, "0", None)


def limiters() -> list[TokenBucket | SlidingWindowCounter]:
    return [TokenBucket(rate=1, capacity=3), SlidingWindowCounter(limit=3, window_s=10)]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        report = simulate_trace(TokenBucket(rate=2, capacity=5), [0.0] * 7)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions], [4, 3, 2, 1, 0, 0, 0])

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=10, capacity=3)
        bucket.check(0.0, 3)
        self.assertEqual(bucket.check(1000.0).remaining, 2.0)

    def test_first_timestamp_does_not_matter(self) -> None:
        for start in (-50.0, 0.0, 1.7e9):
            self.assertEqual(TokenBucket(1, 2).check(start).remaining, 1.0)

    def test_fractional_refill(self) -> None:
        bucket = TokenBucket(rate=0.5, capacity=2)
        bucket.check(0.0, 2)
        decision = bucket.check(1.5)
        self.assertEqual(decision, Decision(1.5, 1.0, False, 0.75, 0.5))

    def test_refill_does_not_drift_over_many_small_steps(self) -> None:
        bucket = TokenBucket(rate=0.1, capacity=1)
        self.assertTrue(bucket.check(0.0).allowed)
        for step in range(1, 1000):
            self.assertFalse(bucket.check(step / 100).allowed)
        decision = bucket.check(10.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_retry_after(self) -> None:
        bucket = TokenBucket(rate=4, capacity=10)
        bucket.check(0.0, 10)
        self.assertEqual(bucket.check(0.0).retry_after_s, 0.25)
        self.assertEqual(bucket.check(0.0, 6).retry_after_s, 1.5)
        self.assertEqual(bucket.check(1.0, 6).retry_after_s, 0.5)
        self.assertEqual(bucket.check(1.5, 6).retry_after_s, 0.0)

    def test_retry_after_beyond_float_range_is_infinite(self) -> None:
        bucket = TokenBucket(rate=5e-324, capacity=1)
        bucket.check(0.0)
        self.assertEqual(bucket.check(0.0).retry_after_s, math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        report = simulate_trace(SlidingWindowCounter(limit=3, window_s=10), [0.0] * 5)
        self.assertEqual([d.allowed for d in report.decisions], [True] * 3 + [False] * 2)
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0, 0])

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        counter = SlidingWindowCounter(limit=10, window_s=10)
        counter.check(5.0, 8)
        # 80% of the previous window still overlaps: 10 - 8 * 0.8 - 1.
        self.assertEqual(counter.check(12.0).remaining, 2.6)

    def test_boundary_does_not_allow_a_double_burst(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        report = simulate_trace(counter, [9.9] * 4 + [10.0] * 4)
        self.assertEqual((report.allowed, report.rejected), (4, 4))

    def test_idle_window_clears_usage(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        counter.check(9.0, 4)
        self.assertEqual(counter.check(20.0).remaining, 3.0)

    def test_retry_after_when_current_window_is_full(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        counter.check(2.0, 4)
        # The count must become the previous window (t=10) and decay by 1/4.
        self.assertEqual(counter.check(2.0).retry_after_s, 10.5)
        # The whole limit is only free once the count has decayed entirely.
        self.assertEqual(counter.check(2.0, 4).retry_after_s, 18.0)

    def test_retry_after_when_previous_window_is_decaying(self) -> None:
        counter = SlidingWindowCounter(limit=4, window_s=10)
        counter.check(2.0, 4)
        self.assertEqual(counter.check(11.0), Decision(11.0, 1.0, False, 0.4, 1.5))
        self.assertTrue(counter.check(12.5).allowed)


class TestBothLimiters(unittest.TestCase):
    def test_retry_after_is_sufficient_and_not_early(self) -> None:
        rng = random.Random(181)
        denied = 0
        for _ in range(40):
            quota = rng.randint(1, 9)
            for limiter in (
                TokenBucket(rng.choice([0.1, 0.3, 0.7, 3]), quota),
                SlidingWindowCounter(quota, rng.choice([0.7, 1, 3.3, 60])),
            ):
                now = rng.choice([0.0, 0.1, 1.7e9])
                for _ in range(40):
                    now = round(now + rng.choice([0, 0, 0.1, 0.37]), 2)
                    cost = rng.randint(1, quota)
                    decision = limiter.check(now, cost)
                    self.assertGreaterEqual(decision.remaining, 0)
                    if decision.allowed:
                        self.assertEqual(decision.retry_after_s, 0.0)
                        continue
                    denied += 1
                    wait = decision.retry_after_s
                    self.assertGreater(wait, 0)
                    self.assertTrue(copy.copy(limiter).check(now + wait, cost).allowed)
                    self.assertFalse(copy.copy(limiter).check(now + wait / 2, cost).allowed)
        self.assertGreater(denied, 100)

    def test_denied_requests_consume_nothing(self) -> None:
        for limiter in limiters():
            limiter.check(0.0, 2)
            self.assertFalse(limiter.check(0.0, 2).allowed)
            self.assertTrue(limiter.check(0.0, 1).allowed)

    def test_never_reads_the_wall_clock(self) -> None:
        with (
            mock.patch("time.time", side_effect=AssertionError),
            mock.patch("time.monotonic", side_effect=AssertionError),
        ):
            for limiter in limiters():
                self.assertEqual(simulate_trace(limiter, [0.0, 1.0]).allowed, 2)

    def test_rejects_invalid_parameters(self) -> None:
        for value in INVALID_POSITIVE:
            for build in (
                lambda v: TokenBucket(rate=v, capacity=1),
                lambda v: TokenBucket(rate=1, capacity=v),
                lambda v: SlidingWindowCounter(limit=v, window_s=1),
                lambda v: SlidingWindowCounter(limit=1, window_s=v),
                lambda v: Request(0.0, v),
            ):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    build(value)

    def test_invalid_requests_leave_state_unchanged(self) -> None:
        for limiter in limiters():
            limiter.check(5.0)
            before = dict(vars(limiter))
            bad = [(5.0, cost) for cost in INVALID_POSITIVE]
            bad += [(timestamp, 1) for timestamp in INVALID_TIMESTAMPS]
            bad += [(4.999, 1), (6.0, 3.5)]
            for timestamp, cost in bad:
                with self.subTest(timestamp=timestamp, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.check(timestamp, cost)
                    self.assertEqual(vars(limiter), before)


class TestSimulateTrace(unittest.TestCase):
    def test_bursty_trace_decisions_and_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, Request(1.0, 2), 4.0]
        report = simulate_trace(TokenBucket(rate=1, capacity=2), trace)
        self.assertEqual(
            report.decisions,
            (
                Decision(0.0, 1.0, True, 1.0, 0.0),
                Decision(0.0, 1.0, True, 0.0, 0.0),
                Decision(0.0, 1.0, False, 0.0, 1.0),
                Decision(0.0, 1.0, False, 0.0, 1.0),
                Decision(1.0, 1.0, True, 0.0, 0.0),
                Decision(1.0, 2.0, False, 0.0, 2.0),
                Decision(4.0, 1.0, True, 1.0, 0.0),
            ),
        )
        self.assertEqual((report.total, report.allowed, report.rejected), (7, 4, 3))
        self.assertEqual(report.rejection_rate, 3 / 7)
        self.assertEqual(report.max_retry_after_s, 2.0)
        self.assertEqual(report.longest_rejection_streak, 2)

    def test_empty_trace(self) -> None:
        for limiter in limiters():
            report = simulate_trace(limiter, [])
            self.assertEqual((report.decisions, report.total, report.rejected), ((), 0, 0))
            self.assertEqual((report.rejection_rate, report.max_retry_after_s), (0.0, 0.0))

    def test_is_repeatable_and_leaves_limiter_unchanged(self) -> None:
        for limiter in limiters():
            limiter.check(0.0)
            before = dict(vars(limiter))
            trace = [0.0, 0.0, 0.0, 0.5, 12.0]
            first = simulate_trace(limiter, trace)
            self.assertEqual(first, simulate_trace(limiter, iter(trace)))
            self.assertEqual(first.decisions[0].remaining, 1.0)
            self.assertEqual(vars(limiter), before)

    def test_rejects_invalid_traces(self) -> None:
        bad_traces = [[1.0, 0.5], [0.0, Request(2.0), 1.0], [0.0, Request(1.0, 4)]]
        bad_traces += [[0.0, timestamp] for timestamp in INVALID_TIMESTAMPS]
        bad_traces += [None, 5, "", b"12", [(0.0, 1.0)]]
        for limiter in limiters():
            for trace in bad_traces:
                with self.subTest(trace=trace), self.assertRaises(ValueError):
                    simulate_trace(limiter, trace)

    def test_rejects_invalid_limiter(self) -> None:
        with self.assertRaises(ValueError):
            simulate_trace(None, [0.0])

    def test_report_is_json_serializable(self) -> None:
        report = simulate_trace(TokenBucket(rate=1, capacity=1), [0.0, 0.0])
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(
            data["decisions"][1],
            {
                "timestamp": 0.0,
                "cost": 1.0,
                "allowed": False,
                "remaining": 0.0,
                "retry_after_s": 1.0,
            },
        )
        self.assertEqual(data["rejected"], 1)
        self.assertEqual(data["longest_rejection_streak"], 1)


if __name__ == "__main__":
    unittest.main()
