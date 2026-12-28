import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_211 import (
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
    def test_accepts_positive_numbers(self) -> None:
        config = BucketConfig(capacity=0.5, refill_rate=10)
        self.assertEqual((config.capacity, config.refill_rate), (0.5, 10))

    def test_rejects_invalid_values(self) -> None:
        for capacity, rate in [
            (0, 1),
            (-1, 1),
            (1, 0),
            (1, -0.5),
            (math.inf, 1),
            (1, math.nan),
            (True, 1),
            ("4", 1),
            (None, 1),
        ]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 9  # type: ignore[misc]


class TestRefill(unittest.TestCase):
    def test_adds_tokens_for_elapsed_time(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 11.25)
        self.assertEqual(state, BucketState(tokens=3.5, updated_at=11.25))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=0), CONFIG, 100)
        self.assertEqual(state.tokens, 4)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=2, updated_at=5)
        self.assertEqual(refill(state, CONFIG, 5), BucketState(2, 5))

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=10), CONFIG, 9.5)

    def test_rejects_invalid_now(self) -> None:
        for now in [-1, math.nan, "10", None]:
            with self.subTest(now=now), self.assertRaises(ValueError):
                refill(BucketState(tokens=1, updated_at=0), CONFIG, now)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        self.assertEqual(wait_time(BucketState(4, 0), CONFIG, 4, 0), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_time(BucketState(0, 0), CONFIG, 3, 0), 1.5)

    def test_accounts_for_refill_up_to_now(self) -> None:
        self.assertEqual(wait_time(BucketState(0, 0), CONFIG, 3, 1), 0.5)

    def test_rejects_cost_above_capacity_or_non_positive(self) -> None:
        for cost in [4.5, 0, -1, math.inf, False]:
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                wait_time(BucketState(4, 0), CONFIG, cost, 0)


class TestTokenBucketLimiter(unittest.TestCase):
    def test_fresh_bucket_allows_full_burst_then_denies(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        decisions = [limiter.acquire("api", 0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual(decisions[-1], Decision("api", 0, 1, False, 0, 0.5))

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("api", 0, cost=3)
        denied = limiter.acquire("api", 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 1)
        self.assertEqual(denied.wait_seconds, 0.5)
        self.assertTrue(limiter.acquire("api", 0.5, cost=2).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("a", 0, cost=4)
        self.assertFalse(limiter.acquire("a", 0).allowed)
        self.assertTrue(limiter.acquire("b", 0).allowed)
        self.assertEqual(limiter.keys(), ["a", "b"])

    def test_overrides_apply_per_key(self) -> None:
        tight = BucketConfig(capacity=1, refill_rate=0.25)
        limiter = TokenBucketLimiter(CONFIG, {"slow": tight})
        self.assertIs(limiter.config_for("slow"), tight)
        self.assertIs(limiter.config_for("other"), CONFIG)
        limiter.acquire("slow", 0)
        self.assertEqual(limiter.wait_time("slow", 0), 4.0)
        with self.assertRaises(ValueError):
            limiter.acquire("slow", 1, cost=2)

    def test_state_and_wait_time_do_not_consume(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.state("new", 3), BucketState(4, 3))
        self.assertEqual(limiter.wait_time("new", 3, cost=4), 0.0)
        self.assertEqual(limiter.keys(), [])
        limiter.acquire("new", 3, cost=4)
        self.assertEqual(limiter.state("new", 4), BucketState(2, 4))

    def test_rejects_time_going_backwards_per_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 4)
        self.assertTrue(limiter.acquire("b", 4).allowed)

    def test_rejects_invalid_keys_and_configs(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ["", "   ", None, 7]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                limiter.acquire(key, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"a": 3})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"": CONFIG})


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate([], CONFIG), [])

    def test_orders_by_time_then_input_order(self) -> None:
        records = [
            {"key": "b", "at": 1},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "a", "at": 1},
            {"key": "a", "at": 0},
        ]
        decisions = simulate(records, CONFIG)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("a", 0, True), ("a", 0, False), ("b", 1, True), ("a", 1, True)],
        )
        self.assertEqual(decisions[1].wait_seconds, 0.5)
        self.assertEqual(decisions[3].tokens_remaining, 1)

    def test_is_deterministic(self) -> None:
        records = [{"key": k, "at": t * 0.25} for t in range(20) for k in ("x", "y")]
        self.assertEqual(simulate(records, CONFIG), simulate(records, CONFIG))

    def test_rejects_malformed_records(self) -> None:
        for record in [
            "not a mapping",
            {"at": 0},
            {"key": "", "at": 0},
            {"key": "a"},
            {"key": "a", "at": "0"},
            {"key": "a", "at": -1},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": True},
        ]:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "record 1"):
                    simulate([{"key": "ok", "at": 0}, record], CONFIG)  # type: ignore[list-item]

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            simulate([{"key": "a", "at": 0, "cost": 5}], CONFIG)


if __name__ == "__main__":
    unittest.main()
