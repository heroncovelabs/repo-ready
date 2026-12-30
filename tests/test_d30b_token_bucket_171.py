import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_171 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    parse_bucket_configs,
    refill,
    wait_seconds,
)

BAD_NUMBERS = (True, None, "1", math.nan, math.inf, -math.inf, 10**400)


class TestBucketConfig(unittest.TestCase):
    def test_normalises_to_float(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(config, BucketConfig(capacity=5.0, refill_rate=2.0))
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
            BucketConfig(capacity=1, refill_rate=1).capacity = 2  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_accepts_zero_tokens(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0).tokens, 0.0)

    def test_rejects_invalid_values(self) -> None:
        for bad in (*BAD_NUMBERS, -0.25):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=bad, updated_at=0)  # type: ignore[arg-type]
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=0, updated_at=bad)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_tokens_for_elapsed_time(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=5), self.config, 7.5)
        self.assertEqual(state, BucketState(tokens=6, updated_at=7.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=9, updated_at=0), self.config, 100)
        self.assertEqual(state.tokens, 10.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=3, updated_at=4)
        self.assertEqual(refill(state, self.config, 4), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=0, updated_at=5), self.config, 4.999)

    def test_rejects_invalid_now(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState(tokens=0, updated_at=0), self.config, bad)  # type: ignore[arg-type]


class TestWaitSeconds(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_seconds(BucketState(tokens=2, updated_at=0), self.config, 2), 0.0)

    def test_time_to_cover_deficit(self) -> None:
        self.assertEqual(wait_seconds(BucketState(tokens=0.5, updated_at=0), self.config), 1.0)
        self.assertEqual(wait_seconds(BucketState(tokens=0, updated_at=0), self.config, 4), 8.0)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(tokens=4, updated_at=0)
        for bad in (*BAD_NUMBERS, 0, -1, 4.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(state, self.config, bad)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(
            BucketConfig(capacity=3, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=10, refill_rate=5)},
        )

    def test_new_key_starts_full_and_drains(self) -> None:
        results = [self.limiter.try_acquire("alice", 0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual(results[2], Decision(key="alice", allowed=True, tokens_remaining=0.0, wait_seconds=0.0))
        self.assertEqual(results[3], Decision(key="alice", allowed=False, tokens_remaining=0.0, wait_seconds=1.0))

    def test_refills_over_time(self) -> None:
        self.limiter.try_acquire("alice", 0, cost=3)
        self.assertFalse(self.limiter.try_acquire("alice", 0.5).allowed)
        decision = self.limiter.try_acquire("alice", 1.5, cost=1.5)
        self.assertEqual(decision, Decision(key="alice", allowed=True, tokens_remaining=0.0, wait_seconds=0.0))

    def test_burst_ceiling_after_long_idle(self) -> None:
        self.limiter.try_acquire("alice", 0, cost=3)
        self.assertEqual(self.limiter.peek("alice", 1000).tokens, 3.0)
        self.assertTrue(self.limiter.try_acquire("alice", 1000, cost=3).allowed)

    def test_keys_are_independent_and_overridable(self) -> None:
        self.limiter.try_acquire("alice", 0, cost=3)
        self.assertTrue(self.limiter.try_acquire("bob", 0, cost=3).allowed)
        self.assertEqual(self.limiter.config_for("vip"), BucketConfig(capacity=10, refill_rate=5))
        self.assertTrue(self.limiter.try_acquire("vip", 0, cost=10).allowed)
        self.assertEqual(self.limiter.wait_time("vip", 0, cost=10), 2.0)

    def test_wait_time_does_not_consume(self) -> None:
        self.assertEqual(self.limiter.wait_time("alice", 0, cost=3), 0.0)
        self.assertEqual(self.limiter.snapshot(), [])
        self.limiter.try_acquire("alice", 0, cost=2)
        self.assertEqual(self.limiter.wait_time("alice", 0.5, cost=3), 1.5)
        self.assertEqual(self.limiter.snapshot(), [("alice", BucketState(tokens=1, updated_at=0))])

    def test_denied_attempt_records_refill(self) -> None:
        self.limiter.try_acquire("alice", 0, cost=3)
        decision = self.limiter.try_acquire("alice", 2, cost=3)
        self.assertEqual(decision, Decision(key="alice", allowed=False, tokens_remaining=2.0, wait_seconds=1.0))
        self.assertEqual(self.limiter.snapshot(), [("alice", BucketState(tokens=2, updated_at=2))])

    def test_snapshot_sorted_by_key(self) -> None:
        for key in ("zed", "alice", "mia"):
            self.limiter.try_acquire(key, 0)
        self.assertEqual([key for key, _ in self.limiter.snapshot()], ["alice", "mia", "zed"])

    def test_deterministic_replay(self) -> None:
        events = [("a", 0.0, 1), ("b", 0.25, 2), ("a", 0.5, 3), ("b", 1.0, 2), ("a", 4.0, 1)]

        def replay() -> list[Decision]:
            limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))
            return [limiter.try_acquire(key, now, cost) for key, now, cost in events]

        self.assertEqual(replay(), replay())

    def test_rejects_time_going_backwards(self) -> None:
        self.limiter.try_acquire("alice", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("alice", 4)
        self.assertTrue(self.limiter.try_acquire("bob", 4).allowed)

    def test_rejects_invalid_keys(self) -> None:
        for bad in ("", " ", " alice", "alice\n", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.limiter.try_acquire(bad, 0)  # type: ignore[arg-type]

    def test_rejects_invalid_cost_and_now(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -1, 3.5):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                self.limiter.try_acquire("alice", 0, cost=bad)  # type: ignore[arg-type]
        for bad in BAD_NUMBERS:
            with self.subTest(now=bad), self.assertRaises(ValueError):
                self.limiter.try_acquire("alice", bad)  # type: ignore[arg-type]
        self.assertEqual(self.limiter.snapshot(), [])

    def test_rejects_invalid_construction(self) -> None:
        config = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(config, overrides={"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(config, overrides={" a": config})


class TestParseBucketConfigs(unittest.TestCase):
    def test_parses_and_sorts_by_key(self) -> None:
        records = [
            {"key": "zed", "capacity": 5, "refill_rate": 1},
            {"key": "alice", "capacity": 2.5, "refill_rate": 0.5},
        ]
        configs = parse_bucket_configs(records)
        self.assertEqual(list(configs), ["alice", "zed"])
        self.assertEqual(configs["alice"], BucketConfig(capacity=2.5, refill_rate=0.5))
        self.assertEqual(parse_bucket_configs(reversed(records)), configs)

    def test_empty_input(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})
        self.assertEqual(parse_bucket_configs(iter(())), {})

    def test_rejects_malformed_records(self) -> None:
        for record in (
            ["key", "capacity", "refill_rate"],
            {"key": "a", "capacity": 1},
            {"key": "a", "capacity": 1, "refill_rate": 1, "burst": 2},
            {"key": "", "capacity": 1, "refill_rate": 1},
            {"key": 7, "capacity": 1, "refill_rate": 1},
            {"key": "a", "capacity": "1", "refill_rate": 1},
            {"key": "a", "capacity": 1, "refill_rate": 0},
            {"key": "a", "capacity": math.inf, "refill_rate": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_bucket_configs([record])  # type: ignore[list-item]

    def test_rejects_duplicate_keys(self) -> None:
        record = {"key": "a", "capacity": 1, "refill_rate": 1}
        with self.assertRaises(ValueError):
            parse_bucket_configs([record, dict(record)])


if __name__ == "__main__":
    unittest.main()
