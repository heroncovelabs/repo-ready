import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_token_bucket_231 import (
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
    def test_coerces_numbers_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=0.5)
        self.assertEqual(config, BucketConfig(capacity=3.0, refill_rate=0.5))
        self.assertIsInstance(config.capacity, float)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 10  # type: ignore[misc]

    def test_rejects_non_positive_values(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_finite_values(self) -> None:
        for bad in [math.inf, -math.inf, math.nan]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)

    def test_rejects_non_numbers(self) -> None:
        for bad in [True, "1", None, [1]]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        for tokens, updated_at in [(-1, 0), (0, -1), (math.nan, 0), (0, math.inf)]:
            with self.subTest(tokens=tokens, updated_at=updated_at):
                with self.assertRaises(ValueError):
                    BucketState(tokens=tokens, updated_at=updated_at)
        with self.assertRaises(TypeError):
            BucketState(tokens="1", updated_at=0)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1.0, updated_at=10.0), CONFIG, 11.0)
        self.assertEqual(state, BucketState(tokens=3.0, updated_at=11.0))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=1.0, updated_at=0.0), CONFIG, 100.0)
        self.assertEqual(state.tokens, 4.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=2.5, updated_at=3.0)
        self.assertEqual(refill(state, CONFIG, 3.0), state)

    def test_rejects_clock_moving_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=0.0, updated_at=5.0), CONFIG, 4.5)

    def test_rejects_invalid_now(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        for bad in [-1, math.nan, math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    refill(state, CONFIG, bad)
        with self.assertRaises(TypeError):
            refill(state, CONFIG, "1")  # type: ignore[arg-type]


class TestWaitSeconds(unittest.TestCase):
    def test_zero_when_affordable(self) -> None:
        self.assertEqual(wait_seconds(4, 4, CONFIG), 0.0)
        self.assertEqual(wait_seconds(1.5, 1, CONFIG), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_seconds(0, 1, CONFIG), 0.5)
        self.assertEqual(wait_seconds(1, 4, CONFIG), 1.5)

    def test_rejects_invalid_cost(self) -> None:
        for bad in [0, -1, 4.5, math.nan, math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_seconds(1, bad, CONFIG)
        with self.assertRaises(TypeError):
            wait_seconds(1, False, CONFIG)  # type: ignore[arg-type]

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(-0.5, 1, CONFIG)


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.peek("alice", 7), 4.0)
        self.assertEqual(limiter.snapshot(), [])

    def test_burst_then_refused_with_wait(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        allowed = [limiter.acquire("alice", 0).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, True, False])
        refused = limiter.acquire("alice", 0)
        self.assertEqual(
            refused,
            Decision(
                key="alice",
                at=0.0,
                cost=1.0,
                allowed=False,
                tokens_remaining=0.0,
                wait_seconds=0.5,
            ),
        )

    def test_refill_restores_access(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertTrue(limiter.acquire("alice", 0, cost=4).allowed)
        self.assertEqual(limiter.wait_time("alice", 0.25), 0.25)
        self.assertFalse(limiter.acquire("alice", 0.25).allowed)
        decision = limiter.acquire("alice", 0.5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tokens_remaining, 0.0)

    def test_refused_request_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("alice", 0, cost=3)
        self.assertFalse(limiter.acquire("alice", 0, cost=2).allowed)
        self.assertEqual(limiter.peek("alice", 0), 1.0)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("alice", 0, cost=4)
        self.assertTrue(limiter.acquire("bob", 0, cost=4).allowed)
        self.assertEqual(limiter.peek("alice", 0), 0.0)

    def test_overrides_apply_per_key(self) -> None:
        vip = BucketConfig(capacity=10, refill_rate=5)
        limiter = TokenBucketLimiter(CONFIG, {"vip": vip})
        self.assertEqual(limiter.config_for("vip"), vip)
        self.assertEqual(limiter.config_for("other"), CONFIG)
        self.assertTrue(limiter.acquire("vip", 0, cost=10).allowed)
        with self.assertRaises(ValueError):
            limiter.acquire("other", 0, cost=10)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ["carol", "alice", "bob"]:
            limiter.acquire(key, 1)
        self.assertEqual(
            limiter.snapshot(),
            [
                ("alice", BucketState(tokens=3.0, updated_at=1.0)),
                ("bob", BucketState(tokens=3.0, updated_at=1.0)),
                ("carol", BucketState(tokens=3.0, updated_at=1.0)),
            ],
        )

    def test_rejects_clock_moving_backwards(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("alice", 5)
        with self.assertRaises(ValueError):
            limiter.acquire("alice", 4)
        with self.assertRaises(ValueError):
            limiter.peek("alice", 4)

    def test_rejects_invalid_keys(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for bad in ["", "   ", " alice", "alice\n"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    limiter.acquire(bad, 0)
        with self.assertRaises(TypeError):
            limiter.acquire(1, 0)  # type: ignore[arg-type]

    def test_rejects_invalid_now_and_cost(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        with self.assertRaises(ValueError):
            limiter.acquire("alice", -1)
        with self.assertRaises(ValueError):
            limiter.acquire("alice", math.nan)
        with self.assertRaises(ValueError):
            limiter.acquire("alice", 0, cost=0)
        with self.assertRaises(ValueError):
            limiter.wait_time("alice", 0, cost=5)
        self.assertEqual(limiter.snapshot(), [])

    def test_rejects_invalid_construction(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(CONFIG, {"vip": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"": CONFIG})


class TestSimulate(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(simulate([], CONFIG), [])

    def test_orders_by_time_and_keeps_ties_stable(self) -> None:
        records = [
            {"key": "b", "at": 1},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "c", "at": 1},
            {"key": "a", "at": 0},
        ]
        decisions = simulate(records, CONFIG)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("a", 0.0, True), ("a", 0.0, False), ("b", 1.0, True), ("c", 1.0, True)],
        )
        self.assertEqual(decisions[1].wait_seconds, 0.5)

    def test_is_deterministic(self) -> None:
        records = [{"key": "k", "at": t / 4} for t in range(12)]
        self.assertEqual(simulate(records, CONFIG), simulate(records, CONFIG))

    def test_uses_overrides(self) -> None:
        overrides = {"vip": BucketConfig(capacity=8, refill_rate=1)}
        decisions = simulate([{"key": "vip", "at": 0, "cost": 8}], CONFIG, overrides)
        self.assertTrue(decisions[0].allowed)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ({"at": 0}, ValueError),
            ({"key": "a"}, ValueError),
            ({"key": "a", "at": 0, "extra": 1}, ValueError),
            ({"key": "", "at": 0}, ValueError),
            ({"key": "a", "at": -1}, ValueError),
            ({"key": "a", "at": math.inf}, ValueError),
            ({"key": "a", "at": 0, "cost": 0}, ValueError),
            ({"key": "a", "at": 0, "cost": 5}, ValueError),
            ({"key": "a", "at": "0"}, TypeError),
            ({"key": "a", "at": 0, "cost": True}, TypeError),
            ({"key": None, "at": 0}, TypeError),
            (["a", 0], TypeError),
        ]
        for record, error in cases:
            with self.subTest(record=record):
                with self.assertRaises(error):
                    simulate([{"key": "ok", "at": 0}, record], CONFIG)


if __name__ == "__main__":
    unittest.main()
