import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d25o5_036 import (
    Decision,
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

BAD_NUMBERS = (math.nan, math.inf, -math.inf, 10**400, "1", None, True)


def allowed(report) -> list[bool]:
    return [decision.allowed for decision in report.decisions]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        report = simulate(TokenBucket(rate=2, capacity=5), [0.0] * 7)
        self.assertEqual(allowed(report), [True] * 5 + [False] * 2)
        self.assertEqual(
            [d.remaining_tokens for d in report.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0] * 5 + [0.5] * 2)

    def test_refill_has_no_float_drift(self) -> None:
        bucket = TokenBucket(rate=10, capacity=10)
        bucket.request(0.0, 10)
        self.assertEqual(bucket.request(0.7, 7), Decision(0.7, 7.0, True, 0.0, 0.0))

        steady = simulate(TokenBucket(rate=10, capacity=1), [i / 10 for i in range(2000)])
        self.assertEqual(steady.rejected_requests, 0)
        self.assertEqual({d.remaining_tokens for d in steady.decisions}, {0.0})

    def test_partial_refill_is_kept_across_denials(self) -> None:
        bucket = TokenBucket(rate=1, capacity=1)
        bucket.request(0.0)
        self.assertEqual(bucket.request(0.25), Decision(0.25, 1.0, False, 0.75, 0.25))
        self.assertEqual(bucket.request(0.75), Decision(0.75, 1.0, False, 0.25, 0.75))
        self.assertTrue(bucket.request(1.0).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=100, capacity=3)
        bucket.request(0.0, 3)
        self.assertEqual(bucket.request(1000.0).remaining_tokens, 2.0)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate=4, capacity=10)
        bucket.request(0.0, 9)
        self.assertEqual(bucket.request(0.0, 3).retry_after_s, 0.5)
        self.assertEqual(bucket.request(0.0, 10).retry_after_s, 2.25)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_then_waits_for_it_to_fade(self) -> None:
        report = simulate(SlidingWindowCounter(capacity=10, window_s=10), [0.0] * 11)
        self.assertEqual(allowed(report), [True] * 10 + [False])
        self.assertEqual(report.decisions[-1], Decision(0.0, 1.0, False, 11.0, 0.0))

    def test_previous_window_is_weighted_by_overlap(self) -> None:
        limiter = SlidingWindowCounter(capacity=10, window_s=10)
        simulate(limiter, [0.0] * 10)
        report = simulate(limiter, [15.0] * 6)
        self.assertEqual(allowed(report), [True] * 5 + [False])
        self.assertEqual(
            [d.remaining_tokens for d in report.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0]
        )
        self.assertEqual(report.decisions[-1].retry_after_s, 1.0)
        self.assertTrue(limiter.request(16.0).allowed)

    def test_full_cost_request_waits_for_an_empty_window(self) -> None:
        limiter = SlidingWindowCounter(capacity=1, window_s=10)
        limiter.request(3.0)
        self.assertEqual(limiter.request(4.0).retry_after_s, 16.0)
        self.assertTrue(limiter.request(20.0).allowed)

    def test_retry_may_land_on_the_window_boundary(self) -> None:
        limiter = SlidingWindowCounter(capacity=2, window_s=10)
        report = simulate(limiter, [0.0, 10.0, 10.0, 20.0])
        self.assertEqual(allowed(report), [True, True, False, True])
        self.assertEqual(report.decisions[2].retry_after_s, 10.0)

    def test_idle_windows_clear_history(self) -> None:
        limiter = SlidingWindowCounter(capacity=5, window_s=1)
        limiter.request(0.0, 5)
        self.assertEqual(limiter.request(2.0).remaining_tokens, 4.0)

    def test_negative_timestamps_use_aligned_windows(self) -> None:
        limiter = SlidingWindowCounter(capacity=4, window_s=10)
        limiter.request(-1.0, 4)
        self.assertEqual(limiter.request(5.0).remaining_tokens, 1.0)


class TestBothLimiters(unittest.TestCase):
    def limiters(self):
        return (
            TokenBucket(rate=3, capacity=4),
            TokenBucket(rate=0.7, capacity=2.5),
            SlidingWindowCounter(capacity=4, window_s=1.5),
            SlidingWindowCounter(capacity=7, window_s=0.3),
        )

    def test_waiting_retry_after_is_sufficient_and_necessary(self) -> None:
        rng = random.Random(36)
        for start in (0.0, 1_700_000_000.0):
            for limiter in self.limiters():
                denied = 0
                now = start
                for _ in range(300):
                    now += rng.choice((0.0, 0.0, 0.01, rng.random() / 2))
                    cost = rng.choice((1, 1, 0.3, 2))
                    decision = limiter.request(now, cost)
                    if decision.allowed:
                        self.assertEqual(decision.retry_after_s, 0.0)
                        continue
                    denied += 1
                    wait = decision.retry_after_s
                    self.assertGreater(wait, 0.0)
                    self.assertTrue(copy.deepcopy(limiter).request(now + wait, cost).allowed)
                    if wait > 1e-3:
                        early = copy.deepcopy(limiter).request(now + wait / 2, cost)
                        self.assertFalse(early.allowed)
                self.assertGreater(denied, 0)

    def test_cost_above_capacity_never_succeeds(self) -> None:
        for limiter in self.limiters():
            decision = limiter.request(0.0, 100)
            self.assertFalse(decision.allowed)
            self.assertEqual(decision.retry_after_s, math.inf)
            self.assertEqual(decision.remaining_tokens, limiter.capacity)
            self.assertIsNone(decision.to_dict()["retry_after_s"])

    def test_denied_requests_consume_nothing(self) -> None:
        for limiter in self.limiters():
            before = limiter.request(0.0).remaining_tokens
            self.assertEqual(limiter.request(0.0, 100).remaining_tokens, before)

    def test_deterministic_without_wall_clock(self) -> None:
        trace = [0.0, 0.0, 0.1, Request(0.1, 2), 0.4, 0.4, 2.0]
        first = [simulate(limiter, trace) for limiter in self.limiters()]
        with (
            mock.patch("time.time", side_effect=AssertionError),
            mock.patch("time.monotonic", side_effect=AssertionError),
        ):
            second = [simulate(limiter, trace) for limiter in self.limiters()]
        self.assertEqual(first, second)

    def test_chunked_replay_matches_single_replay(self) -> None:
        trace = [i * 0.13 for i in range(40)]
        for whole, chunked in zip(self.limiters(), self.limiters()):
            parts = simulate(chunked, trace[:17]).decisions + simulate(chunked, trace[17:]).decisions
            self.assertEqual(simulate(whole, trace).decisions, parts)


class TestReport(unittest.TestCase):
    def test_aggregate_rejection_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 5.0]
        report = simulate(TokenBucket(rate=1, capacity=2), trace)
        self.assertEqual(allowed(report), [True, True, False, False, True, False, False, True])
        self.assertEqual(report.total_requests, 8)
        self.assertEqual(report.allowed_requests, 4)
        self.assertEqual(report.rejected_requests, 4)
        self.assertEqual(report.rejection_rate, 0.5)
        self.assertEqual(report.longest_rejection_streak, 2)
        self.assertEqual(report.max_retry_after_s, 1.0)

    def test_empty_trace(self) -> None:
        report = simulate(TokenBucket(rate=1, capacity=1), [])
        self.assertEqual(report.decisions, ())
        self.assertEqual((report.total_requests, report.rejection_rate), (0, 0.0))

    def test_to_dict_is_strict_json(self) -> None:
        report = simulate(TokenBucket(rate=1, capacity=1), [0.0, Request(0.0, 5)])
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        self.assertEqual(data["rejected_requests"], 1)
        self.assertIsNone(data["max_retry_after_s"])
        self.assertEqual(
            data["decisions"][0],
            {
                "timestamp": 0.0,
                "cost": 1.0,
                "allowed": True,
                "retry_after_s": 0.0,
                "remaining_tokens": 0.0,
            },
        )


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_parameters(self) -> None:
        for bad in (0, 0.0, -1, *BAD_NUMBERS):
            builds = (
                lambda: TokenBucket(rate=bad, capacity=1),
                lambda: TokenBucket(rate=1, capacity=bad),
                lambda: SlidingWindowCounter(capacity=bad, window_s=1),
                lambda: SlidingWindowCounter(capacity=1, window_s=bad),
                lambda: Request(0.0, bad),
                lambda: TokenBucket(rate=1, capacity=1).request(0.0, bad),
            )
            for index, build in enumerate(builds):
                with self.subTest(bad=str(bad)[:10], build=index), self.assertRaises(ValueError):
                    build()

    def test_rejects_invalid_timestamps(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=str(bad)[:10]), self.assertRaises(ValueError):
                simulate(TokenBucket(rate=1, capacity=1), [bad])

    def test_backwards_request_leaves_state_unchanged(self) -> None:
        for limiter in (
            TokenBucket(rate=1, capacity=3),
            SlidingWindowCounter(capacity=3, window_s=100),
        ):
            limiter.request(5.0)
            with self.assertRaisesRegex(ValueError, "backwards"):
                limiter.request(4.9)
            self.assertEqual(limiter.request(5.0).remaining_tokens, 1.0)

    def test_invalid_trace_is_rejected_before_any_request_runs(self) -> None:
        for trace in ([1.0, 2.0, 1.5], [1.0, math.nan], [1.0, "2"], "12", None, 3.0):
            with self.subTest(trace=trace):
                bucket = TokenBucket(rate=1, capacity=3)
                with self.assertRaises(ValueError):
                    simulate(bucket, trace)
                self.assertEqual(bucket.request(0.0).remaining_tokens, 2.0)

    def test_trace_may_not_start_before_limiter_clock(self) -> None:
        bucket = TokenBucket(rate=1, capacity=3)
        simulate(bucket, [10.0])
        with self.assertRaises(ValueError):
            simulate(bucket, [9.0])

    def test_rejects_foreign_limiter(self) -> None:
        with self.assertRaises(TypeError):
            simulate(object(), [0.0])


if __name__ == "__main__":
    unittest.main()
