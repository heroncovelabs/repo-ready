import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_231 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


class TestBucketConfig(unittest.TestCase):
    def test_coerces_to_float(self) -> None:
        self.assertEqual(CONFIG, BucketConfig(capacity=4.0, refill_rate=2.0))
        self.assertIsInstance(CONFIG.capacity, float)

    def test_invalid_values_raise(self) -> None:
        for capacity, rate in (
            (0, 1),
            (1, 0),
            (-1, 1),
            (1, -0.5),
            (True, 1),
            ("4", 1),
            (None, 1),
            (math.inf, 1),
            (1, math.nan),
        ):
            with self.subTest(capacity=capacity, rate=rate), self.assertRaises(ValueError):
                BucketConfig(capacity=capacity, refill_rate=rate)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 10  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_strips_key(self) -> None:
        self.assertEqual(BucketState(" api ", 1, 0).key, "api")

    def test_invalid_values_raise(self) -> None:
        for key, tokens, at in (("", 1, 0), (" ", 1, 0), (3, 1, 0), ("k", -1, 0), ("k", 1, -1), ("k", "1", 0)):
            with self.subTest(key=key, tokens=tokens, at=at), self.assertRaises(ValueError):
                BucketState(key, tokens, at)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_adds_tokens_by_elapsed_time(self) -> None:
        state = refill(BucketState("k", 0, 10), CONFIG, 11.25)
        self.assertEqual(state, BucketState("k", 2.5, 11.25))

    def test_caps_at_burst_ceiling(self) -> None:
        self.assertEqual(refill(BucketState("k", 3, 0), CONFIG, 100).tokens, 4.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState("k", 1.5, 7)
        self.assertEqual(refill(state, CONFIG, 7), state)

    def test_backwards_time_raises(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState("k", 1, 5), CONFIG, 4.5)

    def test_invalid_now_raises(self) -> None:
        for bad in (-1, math.inf, "5", None, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState("k", 1, 0), CONFIG, bad)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_affordable(self) -> None:
        self.assertEqual(wait_time(BucketState("k", 2, 0), CONFIG, 2), 0.0)
        self.assertEqual(wait_time(BucketState("k", 0, 0), CONFIG, 0), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time(BucketState("k", 0.5, 0), CONFIG, 3), 1.25)
        self.assertEqual(wait_time(BucketState("k", 0, 0), CONFIG), 0.5)

    def test_full_capacity_cost_is_allowed(self) -> None:
        self.assertEqual(wait_time(BucketState("k", 0, 0), CONFIG, 4), 2.0)

    def test_cost_over_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            wait_time(BucketState("k", 4, 0), CONFIG, 4.5)

    def test_invalid_cost_raises(self) -> None:
        for bad in (-1, math.nan, "1", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_time(BucketState("k", 4, 0), CONFIG, bad)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full_and_bursts(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        decisions = [limiter.try_acquire("a", 0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual([d.tokens_remaining for d in decisions], [3.0, 2.0, 1.0, 0.0, 0.0])
        self.assertEqual(decisions[-1], Decision("a", 0.0, 1.0, False, 0.0, 0.5))

    def test_refills_between_calls(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertTrue(limiter.try_acquire("a", 0, cost=4).allowed)
        self.assertFalse(limiter.try_acquire("a", 0.25).allowed)
        decision = limiter.try_acquire("a", 0.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tokens_remaining, 0.0)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=4)
        self.assertTrue(limiter.try_acquire("b", 0, cost=4).allowed)
        self.assertEqual(limiter.wait_time("a", 0), 0.5)
        self.assertEqual(limiter.wait_time("c", 0, cost=4), 0.0)

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=3)
        self.assertFalse(limiter.try_acquire("a", 0, cost=2).allowed)
        self.assertTrue(limiter.try_acquire("a", 0, cost=1).allowed)

    def test_peek_does_not_consume_or_track(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.peek(" a ", 3), BucketState("a", 4, 3))
        self.assertEqual(limiter.snapshot(), ())

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("zeta", "alpha", "mid"):
            limiter.try_acquire(key, 1)
        self.assertEqual([s.key for s in limiter.snapshot()], ["alpha", "mid", "zeta"])
        self.assertTrue(all(s.tokens == 3.0 for s in limiter.snapshot()))

    def test_backwards_time_per_key_raises(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 4)
        self.assertTrue(limiter.try_acquire("b", 4).allowed)

    def test_invalid_arguments_raise(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key, now, cost in (("", 0, 1), (None, 0, 1), ("a", -1, 1), ("a", 0, 5), ("a", 0, -1)):
            with self.subTest(key=key, now=now, cost=cost), self.assertRaises(ValueError):
                limiter.try_acquire(key, now, cost)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(), ())

    def test_requires_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate([], CONFIG), [])

    def test_replays_in_time_then_key_order(self) -> None:
        requests = [
            {"key": "b", "at": 1},
            {"key": "a", "at": 1, "cost": 4},
            {"key": "a", "at": 0, "cost": 2},
            {"key": "a", "at": 1.5},
        ]
        decisions = simulate(requests, CONFIG)
        self.assertEqual([(d.key, d.at) for d in decisions], [("a", 0.0), ("a", 1.0), ("b", 1.0), ("a", 1.5)])
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True])
        self.assertEqual([d.tokens_remaining for d in decisions], [2.0, 0.0, 3.0, 0.0])

    def test_order_independent_of_input_order(self) -> None:
        requests = [{"key": k, "at": t} for k in ("x", "y") for t in (0, 0, 0.1, 0.2)]
        self.assertEqual(simulate(requests, CONFIG), simulate(list(reversed(requests)), CONFIG))

    def test_accepts_generator(self) -> None:
        decisions = simulate(({"key": "k", "at": t} for t in (0, 0, 0, 0, 0)), CONFIG)
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True, False])
        self.assertEqual(decisions[-1].wait_seconds, 0.5)

    def test_malformed_records_raise(self) -> None:
        for record in (
            "k",
            {"key": "k"},
            {"at": 0},
            {"key": "", "at": 0},
            {"key": "k", "at": "0"},
            {"key": "k", "at": -1},
            {"key": "k", "at": 0, "cost": 4.5},
            {"key": "k", "at": 0, "cost": None},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                simulate([{"key": "ok", "at": 0}, record], CONFIG)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
