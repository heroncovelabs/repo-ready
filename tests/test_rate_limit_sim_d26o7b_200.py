import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d26o7b_200 import (
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


def allowed(result) -> list[bool]:
    return [decision.allowed for decision in result.decisions]


def make_limiters() -> list:
    return [TokenBucket(rate=2, capacity=5), SlidingWindowCounter(limit=5, window_s=2.5)]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(rate=2, capacity=5), [0.0] * 7)
        self.assertEqual(allowed(result), [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4, 3, 2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0] * 5 + [0.5] * 2)

    def test_partial_refill_and_retry_after(self) -> None:
        bucket = TokenBucket(rate=2, capacity=5)
        bucket.acquire(0.0, 5)
        denied = bucket.acquire(0.25)
        self.assertFalse(denied.allowed)
        self.assertEqual((denied.remaining, denied.retry_after_s), (0.5, 0.25))
        self.assertTrue(bucket.acquire(0.5).allowed)

    def test_retry_after_scales_with_cost(self) -> None:
        bucket = TokenBucket(rate=2, capacity=5)
        bucket.acquire(10.0, 4)
        self.assertEqual(bucket.acquire(10.0, 4).retry_after_s, 1.5)

    def test_refill_does_not_drift(self) -> None:
        bucket = TokenBucket(rate=10, capacity=10)
        bucket.acquire(0.0, 10)
        for i in range(1, 1001):
            decision = bucket.acquire(i / 10)
            self.assertTrue(decision.allowed)
            self.assertEqual(decision.remaining, 0.0)

    def test_refill_treats_timestamps_as_decimals(self) -> None:
        bucket = TokenBucket(rate=10, capacity=10)
        bucket.acquire(0.0, 10)
        self.assertTrue(bucket.acquire(0.3, 3).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(rate=2, capacity=5)
        bucket.acquire(0.0, 5)
        self.assertEqual(bucket.acquire(1000.0).remaining, 4.0)

    def test_unrepresentable_wait_is_infinite(self) -> None:
        bucket = TokenBucket(rate=5e-324, capacity=1)
        bucket.acquire(0.0)
        self.assertEqual(bucket.acquire(0.0).retry_after_s, math.inf)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        result = simulate(SlidingWindowCounter(limit=10, window_s=60), [0.0] * 11)
        self.assertEqual(allowed(result), [True] * 10 + [False])
        self.assertEqual([d.remaining for d in result.decisions], [*range(9, -1, -1), 0])
        # 6 s into the next window the burst weighs 9, leaving room for one.
        self.assertEqual(result.decisions[-1].retry_after_s, 66.0)

    def test_window_boundary_does_not_reset_quota(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        limiter.acquire(0.0, 10)
        denied = limiter.acquire(60.0)
        self.assertFalse(denied.allowed)
        self.assertEqual((denied.remaining, denied.retry_after_s), (0.0, 6.0))

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        limiter.acquire(0.0, 10)
        result = simulate(limiter, [90.0] * 6)
        self.assertEqual(allowed(result), [True] * 5 + [False])
        self.assertEqual(result.decisions[-1].retry_after_s, 6.0)
        self.assertTrue(limiter.acquire(96.0).allowed)

    def test_full_limit_waits_until_everything_slid_out(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        limiter.acquire(0.0)
        self.assertEqual(limiter.acquire(30.0, 10).retry_after_s, 90.0)

    def test_idle_windows_are_forgotten(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        limiter.acquire(59.0, 10)
        self.assertEqual(limiter.acquire(120.0).remaining, 9.0)

    def test_negative_timestamps(self) -> None:
        limiter = SlidingWindowCounter(limit=10, window_s=60)
        limiter.acquire(-60.0, 10)
        self.assertEqual(limiter.acquire(0.0).retry_after_s, 6.0)


class TestRetryAfter(unittest.TestCase):
    def test_retry_is_admitted_on_time_but_not_earlier(self) -> None:
        for offset in (0.0, 1.7e9):
            for limiter in (TokenBucket(3.3, 7), SlidingWindowCounter(7, 2.1)):
                rng = random.Random(7)
                now, denials = offset, 0
                for _ in range(400):
                    now += rng.choice([0.0, 0.0, rng.random()])
                    cost = rng.choice([1, 0.7, 3])
                    decision = limiter.acquire(now, cost)
                    if decision.allowed:
                        continue
                    denials += 1
                    wait = decision.retry_after_s
                    self.assertGreater(wait, 0)
                    self.assertTrue(copy.deepcopy(limiter).acquire(now + wait, cost).allowed)
                    if wait > 1e-3:
                        early = copy.deepcopy(limiter).acquire(now + wait * 0.99, cost)
                        self.assertFalse(early.allowed)
                self.assertGreater(denials, 0)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 7 + [1.0] * 3 + [Request(10.0, 5)]
        result = simulate(TokenBucket(rate=2, capacity=5), trace)
        self.assertEqual(
            allowed(result), [True] * 5 + [False] * 2 + [True] * 2 + [False] + [True]
        )
        self.assertEqual(
            result.stats.to_dict(),
            {
                "total": 11,
                "allowed": 8,
                "denied": 3,
                "rejection_rate": 3 / 11,
                "max_retry_after_s": 0.5,
            },
        )

    def test_empty_trace(self) -> None:
        for limiter in make_limiters():
            result = simulate(limiter, [])
            self.assertEqual(result.decisions, ())
            self.assertEqual((result.stats.total, result.stats.rejection_rate), (0, 0.0))

    def test_deterministic_without_wall_clock(self) -> None:
        trace = [0.0] * 6 + [0.7, 0.7, 3.1]
        first = [simulate(limiter, trace) for limiter in make_limiters()]
        clocks = ("time.time", "time.monotonic", "time.perf_counter")
        patches = [mock.patch(name, side_effect=AssertionError) for name in clocks]
        for patch in patches:
            patch.start()
        try:
            second = [simulate(limiter, trace) for limiter in make_limiters()]
        finally:
            for patch in patches:
                patch.stop()
        self.assertEqual(first, second)

    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(simulate(TokenBucket(1, 1), [0.0, 0.0]).to_dict()))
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


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_parameters(self) -> None:
        for bad in (0, -1, -0.5, math.nan, math.inf, -math.inf, 10**400, True, "1", None):
            for build in (
                lambda: TokenBucket(bad, 1),
                lambda: TokenBucket(1, bad),
                lambda: SlidingWindowCounter(bad, 1),
                lambda: SlidingWindowCounter(1, bad),
                lambda: Request(0.0, bad),
                lambda: TokenBucket(1, 1).acquire(0.0, bad),
            ):
                with self.subTest(bad=str(bad)[:10]), self.assertRaises(ValueError):
                    build()

    def test_rejects_invalid_traces_without_changing_state(self) -> None:
        traces = [
            [1.0, 0.5],
            [0.0, math.nan],
            [0.0, math.inf],
            [0.0, "1"],
            [0.0, None],
            [0.0, True],
            [0.0, Request(1.0, 6)],
            "123",
            None,
        ]
        for trace in traces:
            for limiter in make_limiters():
                with self.subTest(trace=trace, limiter=type(limiter).__name__):
                    with self.assertRaises(ValueError):
                        simulate(limiter, trace)
                    self.assertEqual(limiter.acquire(0.0).remaining, 4.0)

    def test_rejects_time_going_backwards_between_calls(self) -> None:
        for limiter in make_limiters():
            limiter.acquire(5.0)
            with self.assertRaises(ValueError):
                limiter.acquire(4.9)
            with self.assertRaises(ValueError):
                simulate(limiter, [4.9])
            self.assertEqual(limiter.acquire(5.0).remaining, 3.0)

    def test_rejects_unknown_limiter(self) -> None:
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])


if __name__ == "__main__":
    unittest.main()
