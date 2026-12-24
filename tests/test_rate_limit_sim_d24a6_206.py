import copy
import json
import math
import random
import unittest
from unittest import mock

from repo_ready.rate_limit_sim_d24a6_206 import (
    Decision,
    RejectionStats,
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)

NOT_POSITIVE = (0, -1, -0.5, math.nan, math.inf, -math.inf, True, "1", None, 10**400)
NOT_FINITE = (math.nan, math.inf, -math.inf, True, "1", None, 10**400)


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        result = simulate(TokenBucket(5, 2), [0.0] * 7)
        self.assertEqual([d.allowed for d in result.decisions], [True] * 5 + [False] * 2)
        self.assertEqual([d.remaining for d in result.decisions], [4, 3, 2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after_s for d in result.decisions], [0] * 5 + [0.5] * 2)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(5, 2)
        bucket.allow(0.0, 5)
        self.assertEqual(bucket.allow(1.0).remaining, 1.0)
        self.assertEqual(bucket.allow(1000.0).remaining, 4.0)

    def test_refill_does_not_drift(self) -> None:
        bucket = TokenBucket(100, 0.1)
        bucket.allow(0.0, 100)
        for i in range(1, 1001):
            decision = bucket.allow(i / 10, 100)
            self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 10.0)
        self.assertEqual(decision.retry_after_s, 900.0)

    def test_requests_at_exactly_the_refill_rate_are_all_allowed(self) -> None:
        result = simulate(TokenBucket(1, 10), [i / 10 for i in range(500)])
        self.assertEqual(result.stats.rejected, 0)

    def test_retry_after_accounts_for_cost_and_partial_refill(self) -> None:
        bucket = TokenBucket(10, 4)
        bucket.allow(0.0, 10)
        denied = bucket.allow(0.5, 3)
        self.assertEqual(denied, Decision(0.5, 3.0, False, 2.0, 0.25))
        self.assertTrue(bucket.allow(0.75, 3).allowed)

    def test_cost_above_capacity_never_succeeds(self) -> None:
        denied = TokenBucket(5, 1).allow(0.0, 6)
        self.assertEqual(denied, Decision(0.0, 6.0, False, 5.0, None))

    def test_unrepresentable_wait_is_none(self) -> None:
        bucket = TokenBucket(1e300, 1e-300)
        bucket.allow(0.0, 1e300)
        self.assertIsNone(bucket.allow(0.0, 1e300).retry_after_s)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_then_waits_for_next_window_to_decay(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        burst = [limiter.allow(30.0) for _ in range(10)]
        self.assertTrue(all(d.allowed for d in burst))
        self.assertEqual([d.remaining for d in burst], list(range(9, -1, -1)))
        self.assertEqual(limiter.allow(30.0), Decision(30.0, 1.0, False, 0.0, 36.0))
        self.assertFalse(limiter.allow(65.9).allowed)
        self.assertEqual(limiter.allow(66.0), Decision(66.0, 1.0, True, 0.0, 0.0))

    def test_retry_within_current_window_and_weighted_remaining(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.allow(30.0, 10)
        limiter.allow(66.0)
        self.assertEqual(limiter.allow(66.0).retry_after_s, 6.0)
        self.assertEqual(limiter.allow(75.0), Decision(75.0, 1.0, True, 0.5, 0.0))

    def test_full_cost_waits_until_usage_is_gone(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.allow(30.0, 1)
        self.assertEqual(limiter.allow(30.0, 10).retry_after_s, 90.0)
        self.assertTrue(limiter.allow(120.0, 10).allowed)

    def test_idle_windows_clear_usage(self) -> None:
        limiter = SlidingWindowCounter(10, 60)
        limiter.allow(30.0, 10)
        self.assertEqual(limiter.allow(200.0).remaining, 9.0)

    def test_negative_timestamps(self) -> None:
        limiter = SlidingWindowCounter(2, 10)
        limiter.allow(-5.0, 2)
        self.assertEqual(limiter.allow(-5.0).retry_after_s, 10.0)
        self.assertTrue(limiter.allow(5.0).allowed)

    def test_cost_above_limit_never_succeeds(self) -> None:
        denied = SlidingWindowCounter(5, 1).allow(0.0, 6)
        self.assertEqual(denied, Decision(0.0, 6.0, False, 5.0, None))


class TestRetryAfter(unittest.TestCase):
    def test_is_sufficient_and_minimal(self) -> None:
        rng = random.Random(206)
        denied = 0
        for limiter in (TokenBucket(5, 0.7), SlidingWindowCounter(5, 3.3)):
            now = 0.0
            for _ in range(500):
                now += rng.choice((0.0, 0.1, rng.random()))
                decision = limiter.allow(now, rng.choice((0.5, 1, 2.3)))
                if decision.allowed:
                    continue
                denied += 1
                retry_at = now + decision.retry_after_s
                self.assertGreater(retry_at, now)
                self.assertTrue(copy.deepcopy(limiter).allow(retry_at, decision.cost).allowed)
                early = retry_at - 1e-6
                if early > now:
                    self.assertFalse(copy.deepcopy(limiter).allow(early, decision.cost).allowed)
        self.assertGreater(denied, 100)


class TestSimulate(unittest.TestCase):
    def test_bursty_trace_stats(self) -> None:
        trace = [0.0] * 4 + [Request(1.0, 2)] + [10.0] * 3
        result = simulate(TokenBucket(3, 1), trace)
        self.assertEqual(
            [d.allowed for d in result.decisions],
            [True, True, True, False, False, True, True, True],
        )
        self.assertEqual(result.stats, RejectionStats(8, 6, 2, 0.25, 1.0))

    def test_sliding_window_trace_stats(self) -> None:
        result = simulate(SlidingWindowCounter(2, 10), [5.0, 5.0, 5.0, 15.0])
        self.assertEqual([d.allowed for d in result.decisions], [True, True, False, True])
        self.assertEqual(result.stats, RejectionStats(4, 3, 1, 0.25, 10.0))

    def test_empty_trace(self) -> None:
        result = simulate(TokenBucket(1, 1), [])
        self.assertEqual(result.decisions, ())
        self.assertEqual(result.stats, RejectionStats(0, 0, 0, 0.0, 0.0))

    def test_repeatable_without_wall_clock(self) -> None:
        trace = [0.0, 0.0, 0.3, 0.3, 1.7]
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            with (
                mock.patch("time.time", side_effect=AssertionError),
                mock.patch("time.monotonic", side_effect=AssertionError),
            ):
                first = simulate(limiter, trace)
                second = simulate(limiter, iter(trace))
            self.assertEqual(first, second)

    def test_to_dict_is_json_serializable(self) -> None:
        data = simulate(TokenBucket(1, 1), [Request(0.0, 2)]).to_dict()
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertIsNone(data["decisions"][0]["retry_after_s"])
        self.assertEqual(data["stats"]["rejected"], 1)


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_parameters(self) -> None:
        for bad in NOT_POSITIVE:
            for build in (
                lambda: TokenBucket(bad, 1),
                lambda: TokenBucket(1, bad),
                lambda: SlidingWindowCounter(bad, 1),
                lambda: SlidingWindowCounter(1, bad),
                lambda: Request(0.0, bad),
            ):
                with self.subTest(bad=type(bad)), self.assertRaises(ValueError):
                    build()

    def test_rejects_invalid_timestamps(self) -> None:
        for bad in NOT_FINITE:
            for limiter in (TokenBucket(1, 1), SlidingWindowCounter(1, 1)):
                with self.subTest(bad=type(bad)):
                    with self.assertRaises(ValueError):
                        limiter.allow(bad)
                    with self.assertRaises(ValueError):
                        simulate(limiter, [0.0, bad])

    def test_failed_calls_leave_state_untouched(self) -> None:
        for limiter in (TokenBucket(3, 1), SlidingWindowCounter(3, 100)):
            limiter.allow(5.0)
            with self.assertRaises(ValueError):
                limiter.allow(4.9)
            with self.assertRaises(ValueError):
                limiter.allow(50.0, -1)
            with self.assertRaises(ValueError):
                simulate(limiter, [6.0, 7.0, 6.5])
            self.assertEqual(limiter.allow(5.0).remaining, 1.0)

    def test_rejects_invalid_trace_and_limiter(self) -> None:
        for bad in (None, 1.0, "123", b"123"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                simulate(TokenBucket(1, 1), bad)
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])


if __name__ == "__main__":
    unittest.main()
