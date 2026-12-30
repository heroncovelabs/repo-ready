import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_token_bucket_171 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    process_requests,
    refill,
    wait_seconds,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)
BAD_NUMBERS = (True, None, "1", float("nan"), float("inf"), float("-inf"))


class TestBucketConfig(unittest.TestCase):
    def test_normalises_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=1)
        self.assertEqual((config.capacity, config.refill_rate), (3.0, 1.0))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_invalid_values(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -1, -0.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 10  # type: ignore[misc]


class TestRefillMath(unittest.TestCase):
    def test_refills_linearly(self) -> None:
        state = BucketState(tokens=0.0, updated_at=10.0)
        self.assertEqual(refill(state, CONFIG, 11.0), BucketState(tokens=2.0, updated_at=11.0))
        self.assertEqual(refill(state, CONFIG, 10.5).tokens, 1.0)

    def test_caps_at_burst_ceiling(self) -> None:
        state = BucketState(tokens=3.0, updated_at=0.0)
        self.assertEqual(refill(state, CONFIG, 100.0).tokens, 4.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=1.5, updated_at=5.0)
        self.assertEqual(refill(state, CONFIG, 5.0), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=0.0, updated_at=5.0), CONFIG, 4.999)

    def test_rejects_invalid_now(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        for bad in (*BAD_NUMBERS, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(state, CONFIG, bad)  # type: ignore[arg-type]


class TestWaitSeconds(unittest.TestCase):
    def test_estimates_deficit_over_rate(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        self.assertEqual(wait_seconds(state, CONFIG, 0.0), 0.5)
        self.assertEqual(wait_seconds(state, CONFIG, 0.0, cost=4), 2.0)
        self.assertEqual(wait_seconds(state, CONFIG, 1.0, cost=4), 1.0)

    def test_zero_when_affordable(self) -> None:
        state = BucketState(tokens=4.0, updated_at=0.0)
        self.assertEqual(wait_seconds(state, CONFIG, 0.0, cost=4), 0.0)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(tokens=4.0, updated_at=0.0)
        for bad in (*BAD_NUMBERS, 0, -1, 4.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(state, CONFIG, 0.0, cost=bad)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.peek("api", 7.0), 4.0)
        self.assertEqual(limiter.snapshot(), [])

    def test_burst_then_deny_with_wait(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        allowed = [limiter.acquire("api", 0.0).allowed for _ in range(5)]
        self.assertEqual(allowed, [True, True, True, True, False])
        self.assertEqual(
            limiter.acquire("api", 0.0),
            Decision(key="api", at=0.0, cost=1.0, allowed=False, tokens_remaining=0.0, wait_seconds=0.5),
        )
        self.assertEqual(limiter.wait_time("api", 0.0, cost=3), 1.5)
        self.assertTrue(limiter.acquire("api", 0.5).allowed)

    def test_denied_attempt_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("api", 0.0, cost=3)
        decision = limiter.acquire("api", 0.0, cost=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.tokens_remaining, 1.0)
        self.assertEqual(decision.wait_seconds, 0.5)
        self.assertEqual(limiter.peek("api", 0.0), 1.0)

    def test_full_burst_cost_at_ceiling(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertTrue(limiter.acquire("api", 0.0, cost=4).allowed)
        self.assertEqual(limiter.wait_time("api", 0.0, cost=4), 2.0)
        self.assertTrue(limiter.acquire("api", 2.0, cost=4).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("a", 0.0, cost=4)
        self.assertEqual(limiter.peek("a", 0.0), 0.0)
        self.assertEqual(limiter.peek("b", 0.0), 4.0)

    def test_overrides_apply_per_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG, {"vip": BucketConfig(capacity=10, refill_rate=5)})
        self.assertEqual(limiter.config_for("vip").capacity, 10.0)
        self.assertEqual(limiter.config_for("other"), CONFIG)
        self.assertTrue(limiter.acquire("vip", 0.0, cost=10).allowed)
        self.assertEqual(limiter.wait_time("vip", 0.0, cost=10), 2.0)
        with self.assertRaises(ValueError):
            limiter.acquire("other", 0.0, cost=10)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("zeta", "alpha", "mid"):
            limiter.acquire(key, 1.0)
        self.assertEqual([key for key, _ in limiter.snapshot()], ["alpha", "mid", "zeta"])
        self.assertEqual(limiter.snapshot()[0][1], BucketState(tokens=3.0, updated_at=1.0))

    def test_rejects_time_going_backwards_per_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.acquire("a", 5.0)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 4.0)
        self.assertTrue(limiter.acquire("b", 1.0).allowed)

    def test_rejects_invalid_keys(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for bad in ("", "   ", " a", "a\n", None, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    limiter.acquire(bad, 0.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    limiter.peek(bad, 0.0)  # type: ignore[arg-type]

    def test_rejects_invalid_now_and_cost(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for bad in (*BAD_NUMBERS, -1):
            with self.subTest(now=bad), self.assertRaises(ValueError):
                limiter.acquire("a", bad)  # type: ignore[arg-type]
        for bad in (*BAD_NUMBERS, 0, -1, 4.01):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                limiter.acquire("a", 0.0, cost=bad)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(), [])

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"a": {"capacity": 1}})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {" a": CONFIG})


class TestProcessRequests(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(process_requests([], CONFIG), [])

    def test_replays_chronologically_with_stable_ties(self) -> None:
        records = [
            {"key": "a", "at": 1.0, "cost": 4},
            {"key": "b", "at": 0},
            {"key": "a", "at": 1.0},
            {"key": "a", "at": 1.5},
        ]
        decisions = process_requests(records, CONFIG)
        self.assertEqual(
            [(d.key, d.at, d.allowed, d.tokens_remaining, d.wait_seconds) for d in decisions],
            [
                ("b", 0.0, True, 3.0, 0.0),
                ("a", 1.0, True, 0.0, 0.0),
                ("a", 1.0, False, 0.0, 0.5),
                ("a", 1.5, True, 0.0, 0.0),
            ],
        )

    def test_deterministic_and_accepts_generators(self) -> None:
        records = [{"key": k, "at": t} for k, t in (("x", 2), ("y", 1), ("x", 0))]
        first = process_requests(records, CONFIG)
        second = process_requests((r for r in records), CONFIG)
        self.assertEqual(first, second)
        self.assertEqual([(d.key, d.at) for d in first], [("x", 0.0), ("y", 1.0), ("x", 2.0)])

    def test_uses_overrides(self) -> None:
        overrides = {"vip": BucketConfig(capacity=1, refill_rate=1)}
        decisions = process_requests([{"key": "vip", "at": 0}] * 2, CONFIG, overrides)
        self.assertEqual([d.allowed for d in decisions], [True, False])
        self.assertEqual(decisions[1].wait_seconds, 1.0)

    def test_rejects_malformed_records(self) -> None:
        for record in (
            None,
            ["a", 0],
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": "a", "at": -1},
            {"key": "a", "at": "0"},
            {"key": "a", "at": True},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": 5},
            {"key": "a", "at": 0, "extra": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                process_requests([{"key": "ok", "at": 0}, record], CONFIG)  # type: ignore[list-item]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            process_requests([{"key": "a", "at": 0}, {"key": "a", "at": -2}], CONFIG)


if __name__ == "__main__":
    unittest.main()
