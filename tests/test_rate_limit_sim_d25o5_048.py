import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d25o5_048 import (
    Decision,
    RejectionStats,
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

NOT_POSITIVE_NUMBERS = (0, -1, -0.5, math.nan, math.inf, -math.inf, 10**400, True, "1", None)
NOT_FINITE_NUMBERS = (math.nan, math.inf, -math.inf, 10**400, True, "1", None)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(5, 2), [0.0] * 8)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 3)
        self.assertEqual(
            [d.remaining_tokens for d in result.decisions], [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        )
        self.assertEqual([d.retry_after_s for d in result.decisions], [0.0] * 5 + [0.5] * 3)

    def test_refill_uses_decimal_values(self) -> None:
        # The binary value of 0.7 is slightly below 7/10.
        bucket = TokenBucket(10, 10, initial_tokens=0)
        self.assertEqual(bucket.request(0.7, 7), Decision(0.7, 7.0, True, 0.0, 0.0))

    def test_refill_does_not_drift_over_long_traces(self) -> None:
        result = simulate(TokenBucket(1, 10), [i / 10 for i in range(10_000)])
        self.assertEqual(result.stats.denied, 0)
        self.assertEqual({d.remaining_tokens for d in result.decisions}, {0.0})

    def test_fractional_refill_and_cap(self) -> None:
        bucket = TokenBucket(4, 0.5)
        self.assertEqual(bucket.request(0, 4).remaining_tokens, 0.0)
        self.assertEqual(bucket.request(2.5).remaining_tokens, 0.25)
        self.assertEqual(bucket.request(1000).remaining_tokens, 3.0)

    def test_retry_after_covers_only_the_deficit(self) -> None:
        bucket = TokenBucket(10, 4)
        bucket.request(0, 8)
        self.assertEqual(bucket.request(0, 5), Decision(0.0, 5.0, False, 2.0, 0.75))
        self.assertTrue(bucket.request(0.75, 5).allowed)

    def test_start_time_begins_refill(self) -> None:
        bucket = TokenBucket(10, 1, initial_tokens=0, start_time=100)
        self.assertEqual(bucket.request(103).remaining_tokens, 2.0)

    def test_unrepresentable_retry_time_is_infinite(self) -> None:
        bucket = TokenBucket(1e300, 1e-300, initial_tokens=0)
        self.assertEqual(bucket.request(0, 1e300).retry_after_s, math.inf)

    def test_invalid_parameters(self) -> None:
        for bad in NOT_POSITIVE_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(bad, 1)
                with self.assertRaises(ValueError):
                    TokenBucket(1, bad)
        for initial in (-1, 6, math.nan, "1"):
            with self.subTest(initial=initial), self.assertRaises(ValueError):
                TokenBucket(5, 1, initial_tokens=initial)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_then_retry_in_next_window(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        burst = [limiter.request(0) for _ in range(12)]
        self.assertEqual([d.allowed for d in burst], [True] * 10 + [False] * 2)
        self.assertEqual([d.remaining_tokens for d in burst[8:]], [1.0, 0.0, 0.0, 0.0])
        # 10 * (1 - 6/60) = 9 leaves room for one request at t=66.
        self.assertEqual(burst[-1].retry_after_s, 66.0)
        self.assertFalse(limiter.request(65.9).allowed)
        self.assertEqual(limiter.request(66), Decision(66.0, 1.0, True, 0.0, 0.0))

    def test_retry_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.request(0, 10)
        limiter.request(66)
        # Needs 10 * (1 - f) + 1 + 1 <= 10, so f = 0.2 and t = 72.
        self.assertEqual(limiter.request(66).retry_after_s, 6.0)
        self.assertTrue(limiter.request(72).allowed)

    def test_full_limit_request_waits_for_complete_decay(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.request(0, 10)
        self.assertEqual(limiter.request(30, 10).retry_after_s, 90.0)
        self.assertEqual(limiter.request(60, 10).retry_after_s, 60.0)
        self.assertTrue(limiter.request(120, 10).allowed)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.request(0, 10)
        self.assertEqual(limiter.request(90).remaining_tokens, 4.0)

    def test_idle_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.request(59, 10)
        self.assertEqual(limiter.request(120).remaining_tokens, 9.0)

    def test_start_time_aligns_windows(self) -> None:
        limiter = SlidingWindowCounter(10, 60, start_time=30)
        limiter.request(30, 10)
        self.assertEqual(limiter.request(120).remaining_tokens, 4.0)

    def test_invalid_parameters(self) -> None:
        for bad in NOT_POSITIVE_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(bad, 60)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(10, bad)


class TestBothLimiters(unittest.TestCase):
    def limiters(self) -> list[TokenBucket | SlidingWindowCounter]:
        return [TokenBucket(5, 0.7), SlidingWindowCounter(5, 7.3)]

    def test_retry_after_is_sufficient_and_not_excessive(self) -> None:
        for limiter in self.limiters():
            with self.subTest(limiter=type(limiter).__name__):
                rng = random.Random(48)
                now, denied = 0.0, 0
                for _ in range(500):
                    now = round(now + rng.choice((0.0, 0.0, 0.1, 1.3)), 3)
                    cost = rng.choice((0.3, 1.0, 2.5))
                    decision = limiter.request(now, cost)
                    self.assertGreaterEqual(decision.remaining_tokens, 0.0)
                    if decision.allowed:
                        self.assertEqual(decision.retry_after_s, 0.0)
                        continue
                    denied += 1
                    wait = decision.retry_after_s
                    self.assertGreater(wait, 0.0)
                    self.assertTrue(copy.copy(limiter).request(now + wait, cost).allowed)
                    self.assertFalse(copy.copy(limiter).request(now + wait / 2, cost).allowed)
                self.assertGreater(denied, 50)

    def test_invalid_requests_leave_state_unchanged(self) -> None:
        for limiter in self.limiters():
            limiter.request(10, 2)
            before = dict(vars(limiter))
            bad_requests = [(9.999, 1), (11, 5.1)]
            bad_requests += [(bad, 1) for bad in NOT_FINITE_NUMBERS]
            bad_requests += [(11, bad) for bad in NOT_POSITIVE_NUMBERS]
            for timestamp, cost in bad_requests:
                with self.subTest(limiter=type(limiter).__name__, timestamp=timestamp, cost=cost):
                    with self.assertRaises(ValueError):
                        limiter.request(timestamp, cost)
                    self.assertEqual(vars(limiter), before)

    def test_invalid_start_time(self) -> None:
        for bad in NOT_FINITE_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TokenBucket(1, 1, start_time=bad)
                with self.assertRaises(ValueError):
                    SlidingWindowCounter(1, 1, start_time=bad)

    def test_never_reads_the_clock(self) -> None:
        clocks = ("time.time", "time.monotonic", "time.perf_counter")
        for limiter in self.limiters():
            patches = [mock.patch(name, side_effect=AssertionError(name)) for name in clocks]
            with patches[0], patches[1], patches[2]:
                result = simulate(limiter, [0.0] * 6)
            self.assertEqual(result.stats.denied, 1)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, Request(3.0, 2)]
        result = simulate(TokenBucket(2, 1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions], [True, True, False, False, True, False, True]
        )
        self.assertEqual(result.stats, RejectionStats(7, 4, 3, 3 / 7, 2, 1.0))

    def test_repeatable_and_does_not_modify_limiter(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            limiter.request(50, 2)
            before = dict(vars(limiter))
            first = simulate(limiter, [0, 0, 0, 0.5])
            self.assertEqual(simulate(limiter, [0, 0, 0, 0.5]), first)
            self.assertTrue(first.decisions[0].allowed)
            self.assertEqual(vars(limiter), before)

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats, RejectionStats(0, 0, 0, 0.0, 0, 0.0))

    def test_invalid_traces(self) -> None:
        traces = ([0, 2, 1], [-1], [0, math.nan], ["0"], [None], [Request(0, 3)], "12", None)
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            for trace in traces:
                with self.subTest(limiter=type(limiter).__name__, trace=trace):
                    with self.assertRaises(ValueError):
                        simulate(limiter, trace)

    def test_rejects_unknown_limiter(self) -> None:
        with self.assertRaises(TypeError):
            simulate(object(), [])

    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(simulate(TokenBucket(1, 2), [0, 0]).to_dict()))
        self.assertEqual(
            data["decisions"][1],
            {
                "timestamp": 0.0,
                "cost": 1.0,
                "allowed": False,
                "remaining_tokens": 0.0,
                "retry_after_s": 0.5,
            },
        )
        self.assertEqual(data["stats"]["rejection_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
