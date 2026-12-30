import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_191 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    simulate_requests,
    wait_seconds,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)
BAD_NUMBERS = ("1", None, True, math.nan, math.inf, -math.inf, [1])


class TestBucketConfig(unittest.TestCase):
    def test_coerces_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=0.5)
        self.assertEqual((config.capacity, config.refill_rate), (3.0, 0.5))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_positive_and_malformed(self) -> None:
        for bad in (0, -1, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 9  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_accepts_zero(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0), BucketState(0.0, 0.0))

    def test_rejects_negative_and_malformed(self) -> None:
        for bad in (-0.5, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=bad, updated_at=0)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=0, updated_at=bad)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_adds_elapsed_time_times_rate(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 10.5)
        self.assertEqual(state, BucketState(tokens=2, updated_at=10.5))

    def test_caps_at_burst_ceiling(self) -> None:
        self.assertEqual(refill(BucketState(tokens=3, updated_at=0), CONFIG, 100).tokens, 4)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(tokens=1.5, updated_at=7)
        self.assertEqual(refill(state, CONFIG, 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=5), CONFIG, 4.999)

    def test_rejects_malformed_now(self) -> None:
        for bad in (-1, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState(tokens=1, updated_at=0), CONFIG, bad)  # type: ignore[arg-type]


class TestWaitSeconds(unittest.TestCase):
    def test_zero_when_affordable(self) -> None:
        self.assertEqual(wait_seconds(4, 4, CONFIG), 0.0)
        self.assertEqual(wait_seconds(1, 1, CONFIG), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_seconds(0, 1, CONFIG), 0.5)
        self.assertEqual(wait_seconds(1, 4, CONFIG), 1.5)

    def test_rejects_cost_beyond_burst_ceiling(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(4, 4.0001, CONFIG)

    def test_rejects_malformed_cost_and_tokens(self) -> None:
        for bad in (0, -1, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(1, bad, CONFIG)  # type: ignore[arg-type]
        for bad in (-1, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(bad, 1, CONFIG)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.tokens("a", now=0), 4)
        self.assertEqual(limiter.wait_time("a", 4, now=0), 0.0)

    def test_burst_then_deny_then_refill(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        allowed = [limiter.try_acquire("a", now=0).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, True, False])
        denied = limiter.try_acquire("a", now=0.25)
        self.assertEqual(
            denied,
            Decision(key="a", at=0.25, cost=1.0, allowed=False, tokens_remaining=0.5, wait_seconds=0.25),
        )
        granted = limiter.try_acquire("a", now=0.5)
        self.assertTrue(granted.allowed)
        self.assertEqual(granted.tokens_remaining, 0.0)

    def test_wait_time_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 4, now=0)
        self.assertEqual(limiter.wait_time("a", 3, now=0.5), 1.0)
        self.assertEqual(limiter.tokens("a", now=0.5), 1.0)
        self.assertTrue(limiter.try_acquire("a", 3, now=1.5).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 4, now=0)
        self.assertFalse(limiter.try_acquire("a", now=0).allowed)
        self.assertTrue(limiter.try_acquire("b", now=0).allowed)

    def test_per_key_overrides(self) -> None:
        limiter = TokenBucketLimiter(CONFIG, {"vip": BucketConfig(capacity=10, refill_rate=5)})
        self.assertEqual(limiter.config_for("vip").capacity, 10)
        self.assertEqual(limiter.config_for("other"), CONFIG)
        self.assertTrue(limiter.try_acquire("vip", 10, now=0).allowed)
        with self.assertRaises(ValueError):
            limiter.try_acquire("other", 10, now=0)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("c", "a", "b"):
            limiter.try_acquire(key, 2, now=0)
        self.assertEqual(limiter.snapshot(now=0.5), [("a", 3.0), ("b", 3.0), ("c", 3.0)])

    def test_snapshot_empty(self) -> None:
        self.assertEqual(TokenBucketLimiter(CONFIG).snapshot(now=0), [])

    def test_backwards_time_raises_and_keeps_state(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 3, now=5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", now=4)
        self.assertEqual(limiter.tokens("a", now=5), 1.0)

    def test_now_is_keyword_only(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 1, 0)  # type: ignore[misc]

    def test_rejects_malformed_keys(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for bad in ("", " ", " a", "a\n", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.try_acquire(bad, now=0)  # type: ignore[arg-type]

    def test_rejects_malformed_cost(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for bad in (0, -1, 4.5, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.try_acquire("a", bad, now=0)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(now=0), [])

    def test_rejects_malformed_configuration(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"vip": 3})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {" vip": CONFIG})


class TestSimulateRequests(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate_requests([], CONFIG), [])

    def test_replays_in_time_order(self) -> None:
        requests = [
            {"key": "a", "at": 1, "cost": 1},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "a", "at": 0.25},
        ]
        decisions = simulate_requests(requests, CONFIG)
        self.assertEqual([(d.at, d.allowed) for d in decisions], [(0, True), (0.25, False), (1, True)])
        self.assertEqual([d.wait_seconds for d in decisions], [0.0, 0.25, 0.0])
        self.assertEqual(decisions[-1].tokens_remaining, 1.0)

    def test_ordering_is_deterministic_across_keys(self) -> None:
        requests = [{"key": "b", "at": 0}, {"key": "a", "at": 0}, {"key": "c", "at": 0}]
        forward = simulate_requests(requests, CONFIG)
        backward = simulate_requests(list(reversed(requests)), CONFIG)
        self.assertEqual(forward, backward)
        self.assertEqual([d.key for d in forward], ["a", "b", "c"])

    def test_accepts_generator_and_overrides(self) -> None:
        requests = ({"key": "vip", "at": 0, "cost": c} for c in (6, 4))
        decisions = simulate_requests(requests, CONFIG, {"vip": BucketConfig(10, 1)})
        self.assertEqual([d.allowed for d in decisions], [True, True])
        self.assertEqual(decisions[-1].tokens_remaining, 0.0)

    def test_malformed_records_raise(self) -> None:
        for record in (
            "a",
            None,
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": "a", "at": -1},
            {"key": "a", "at": "0"},
            {"key": "a", "at": math.nan},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": True},
            {"key": "a", "at": 0, "cost": 5},
            {"key": "a", "at": 0, "extra": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                simulate_requests([{"key": "ok", "at": 0}, record], CONFIG)  # type: ignore[list-item]

    def test_decision_is_frozen(self) -> None:
        (decision,) = simulate_requests([{"key": "a", "at": 0}], CONFIG)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
