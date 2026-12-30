import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_131 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate,
    wait_seconds,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)


class TestBucketConfig(unittest.TestCase):
    def test_coerces_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=0.5)
        self.assertEqual(config, BucketConfig(capacity=3.0, refill_rate=0.5))
        self.assertIsInstance(config.capacity, float)

    def test_invalid_values_raise(self) -> None:
        for bad in (0, -1, math.inf, -math.inf, math.nan, True, False, "4", None):
            with self.subTest(field="capacity", bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
            with self.subTest(field="refill_rate", bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 10  # type: ignore[misc]


class TestRefill(unittest.TestCase):
    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 11)
        self.assertEqual(state, BucketState(tokens=3, updated_at=11))

    def test_caps_at_burst_ceiling(self) -> None:
        self.assertEqual(refill(BucketState(0, 0), CONFIG, 100).tokens, 4)

    def test_zero_elapsed_is_identity(self) -> None:
        self.assertEqual(refill(BucketState(1.5, 5), CONFIG, 5), BucketState(1.5, 5))

    def test_time_going_backwards_raises(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(1, 5), CONFIG, 4.999)

    def test_tokens_above_capacity_raise(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(4.5, 0), CONFIG, 1)

    def test_invalid_state_raises(self) -> None:
        for bad in (-1, math.nan, math.inf, True, "1", None):
            with self.subTest(field="tokens", bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=bad, updated_at=0)  # type: ignore[arg-type]
            with self.subTest(field="updated_at", bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=0, updated_at=bad)  # type: ignore[arg-type]

    def test_invalid_now_raises(self) -> None:
        for bad in (-1, math.nan, math.inf, True, "5", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState(0, 0), CONFIG, bad)  # type: ignore[arg-type]


class TestWaitSeconds(unittest.TestCase):
    def test_zero_when_affordable(self) -> None:
        self.assertEqual(wait_seconds(4, 4, CONFIG), 0.0)
        self.assertEqual(wait_seconds(1, 1, CONFIG), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_seconds(0, 1, CONFIG), 0.5)
        self.assertEqual(wait_seconds(1, 4, CONFIG), 1.5)

    def test_invalid_inputs_raise(self) -> None:
        cases = [
            (0, 0),
            (0, -1),
            (0, 4.5),
            (0, math.nan),
            (0, True),
            (-1, 1),
            (4.5, 1),
            (math.inf, 1),
            ("1", 1),
        ]
        for tokens, cost in cases:
            with self.subTest(tokens=tokens, cost=cost), self.assertRaises(ValueError):
                wait_seconds(tokens, cost, CONFIG)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full_and_drains(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        results = [limiter.try_acquire("a", 0).allowed for _ in range(5)]
        self.assertEqual(results, [True, True, True, True, False])

    def test_denied_decision_reports_wait_and_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=4)
        denied = limiter.try_acquire("a", 1, cost=3)
        self.assertEqual(
            denied,
            Decision(key="a", at=1.0, cost=3.0, allowed=False, tokens_remaining=2.0, wait_seconds=0.5),
        )
        allowed = limiter.try_acquire("a", 1.5, cost=3)
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.tokens_remaining, 0.0)
        self.assertEqual(allowed.wait_seconds, 0.0)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=4)
        self.assertTrue(limiter.try_acquire("b", 0, cost=4).allowed)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)

    def test_overrides_apply_per_key(self) -> None:
        tight = BucketConfig(capacity=1, refill_rate=0.25)
        limiter = TokenBucketLimiter(CONFIG, overrides={" vip ": tight})
        self.assertEqual(limiter.config_for("vip"), tight)
        self.assertEqual(limiter.config_for("other"), CONFIG)
        limiter.try_acquire("vip", 0)
        self.assertEqual(limiter.wait_time("vip", 0), 4.0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("vip", 0, cost=2)

    def test_keys_are_stripped(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire(" a ", 0, cost=4)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)

    def test_peek_and_wait_time_do_not_mutate(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.peek("a", 3), BucketState(tokens=4, updated_at=3))
        self.assertEqual(limiter.wait_time("a", 3, cost=4), 0.0)
        self.assertEqual(limiter.snapshot(), ())
        limiter.try_acquire("a", 0, cost=4)
        self.assertEqual(limiter.peek("a", 1).tokens, 2)
        self.assertEqual(limiter.wait_time("a", 1, cost=3), 0.5)
        self.assertEqual(limiter.snapshot(), (("a", BucketState(0, 0)),))

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("c", "a", "b"):
            limiter.try_acquire(key, 0)
        self.assertEqual([key for key, _ in limiter.snapshot()], ["a", "b", "c"])

    def test_time_going_backwards_raises(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 4)

    def test_invalid_arguments_raise(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("", "   ", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                limiter.try_acquire(key, 0)  # type: ignore[arg-type]
        for now in (-0.5, math.nan, math.inf, True, "0"):
            with self.subTest(now=now), self.assertRaises(ValueError):
                limiter.try_acquire("a", now)  # type: ignore[arg-type]
        for cost in (0, -1, 5, math.nan, False, "1"):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                limiter.try_acquire("a", 0, cost=cost)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(), ())

    def test_invalid_construction_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, overrides={"": CONFIG})
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, overrides={"a": 5})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, overrides={"a": CONFIG, " a": CONFIG})

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(CONFIG, {})  # type: ignore[misc]


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate([], CONFIG), [])

    def test_replays_in_time_order(self) -> None:
        requests = [
            {"key": "a", "at": 1, "cost": 2},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "a", "at": 1.5, "cost": 2},
        ]
        decisions = simulate(requests, CONFIG)
        self.assertEqual([d.at for d in decisions], [0, 1, 1.5])
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertEqual(decisions[-1].wait_seconds, 0.5)

    def test_order_independent_of_input_order(self) -> None:
        requests = [{"key": k, "at": 0} for k in ("b", "a", "c")] + [{"key": "a", "at": 0, "cost": 4}]
        forward = simulate(requests, CONFIG)
        backward = simulate(list(reversed(requests)), CONFIG)
        self.assertEqual([d.key for d in forward], ["a", "a", "b", "c"])
        self.assertEqual([d.key for d in backward], ["a", "a", "b", "c"])
        # Same-key ties keep input order, so only the cost sequence for "a" flips.
        self.assertEqual([(d.cost, d.allowed) for d in forward[:2]], [(1, True), (4, False)])
        self.assertEqual([(d.cost, d.allowed) for d in backward[:2]], [(4, True), (1, False)])

    def test_generator_input_and_default_cost(self) -> None:
        decisions = simulate(({"key": "k", "at": t} for t in (0, 0)), CONFIG)
        self.assertEqual([d.tokens_remaining for d in decisions], [3, 2])

    def test_overrides(self) -> None:
        decisions = simulate(
            [{"key": "x", "at": 0}, {"key": "x", "at": 0}],
            CONFIG,
            overrides={"x": BucketConfig(capacity=1, refill_rate=1)},
        )
        self.assertEqual([d.allowed for d in decisions], [True, False])

    def test_malformed_records_raise(self) -> None:
        for record in (
            None,
            ["a", 0],
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": "a", "at": -1},
            {"key": "a", "at": "0"},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": 5},
            {"key": "a", "at": 0, "cost": math.nan},
            {"key": "a", "at": 0, "extra": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                simulate([{"key": "ok", "at": 0}, record], CONFIG)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
