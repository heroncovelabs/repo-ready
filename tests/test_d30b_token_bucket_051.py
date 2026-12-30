import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_051 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    parse_bucket_configs,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=4, refill_rate=2)
BAD_NUMBERS = [True, None, "1", math.nan, math.inf, -math.inf]


class TestBucketConfig(unittest.TestCase):
    def test_normalises_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=1)
        self.assertEqual(config, BucketConfig(3.0, 1.0))
        self.assertIsInstance(config.capacity, float)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 9  # type: ignore[misc]

    def test_rejects_invalid_values(self) -> None:
        for bad in [*BAD_NUMBERS, 0, -1]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_state_rejects_invalid_values(self) -> None:
        for bad in [*BAD_NUMBERS, -0.5]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=bad, updated_at=0)  # type: ignore[arg-type]
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=0, updated_at=bad)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_accrues_linearly(self) -> None:
        self.assertEqual(refill(BucketState(0, 10), CONFIG, 11.5), BucketState(3.0, 11.5))

    def test_caps_at_burst_ceiling(self) -> None:
        self.assertEqual(refill(BucketState(1, 0), CONFIG, 100), BucketState(4.0, 100))

    def test_same_instant_is_unchanged(self) -> None:
        self.assertEqual(refill(BucketState(1.5, 7), CONFIG, 7), BucketState(1.5, 7))

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(1, 10), CONFIG, 9.5)

    def test_rejects_invalid_now(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState(1, 0), CONFIG, bad)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        self.assertEqual(wait_time(BucketState(4, 0), CONFIG, 0, cost=4), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time(BucketState(0, 0), CONFIG, 0), 0.5)
        self.assertEqual(wait_time(BucketState(0, 0), CONFIG, 0.5, cost=3), 1.0)

    def test_fractional_cost(self) -> None:
        self.assertEqual(wait_time(BucketState(0.25, 0), CONFIG, 0, cost=0.75), 0.25)

    def test_rejects_invalid_cost(self) -> None:
        for bad in [*BAD_NUMBERS, 0, -1, 4.5]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_time(BucketState(0, 0), CONFIG, 0, cost=bad)  # type: ignore[arg-type]


class TestParseBucketConfigs(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})

    def test_sorted_by_key(self) -> None:
        configs = parse_bucket_configs(
            [
                {"key": "zeta", "capacity": 1, "refill_rate": 0.5},
                {"key": "alpha", "capacity": 10, "refill_rate": 2},
            ]
        )
        self.assertEqual(list(configs), ["alpha", "zeta"])
        self.assertEqual(configs["alpha"], BucketConfig(10, 2))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ["not a mapping"],
            [{"key": "a", "capacity": 1}],
            [{"key": "a", "capacity": 1, "refill_rate": 1, "extra": 0}],
            [{"key": "", "capacity": 1, "refill_rate": 1}],
            [{"key": " a", "capacity": 1, "refill_rate": 1}],
            [{"key": "a\n", "capacity": 1, "refill_rate": 1}],
            [{"key": 5, "capacity": 1, "refill_rate": 1}],
            [{"key": "a", "capacity": "1", "refill_rate": 1}],
            [{"key": "a", "capacity": 1, "refill_rate": 0}],
            [{"key": "a", "capacity": True, "refill_rate": 1}],
            [
                {"key": "a", "capacity": 1, "refill_rate": 1},
                {"key": "a", "capacity": 2, "refill_rate": 1},
            ],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                parse_bucket_configs(records)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(CONFIG, {"vip": BucketConfig(10, 5)})

    def test_new_key_starts_full(self) -> None:
        self.assertEqual(self.limiter.available("user", 0), 4.0)
        self.assertEqual(self.limiter.snapshot(0), [])

    def test_burst_then_deny_then_refill(self) -> None:
        decisions = [self.limiter.try_acquire("user", 0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True, False])
        self.assertEqual(decisions[-1], Decision("user", False, 0.0, 0.5))
        self.assertEqual(self.limiter.wait_time("user", 0.25), 0.25)
        self.assertEqual(self.limiter.try_acquire("user", 0.5), Decision("user", True, 0.0, 0.0))

    def test_denied_attempt_spends_nothing(self) -> None:
        self.limiter.try_acquire("user", 0, cost=3.5)
        denied = self.limiter.try_acquire("user", 0, cost=2)
        self.assertEqual(denied, Decision("user", False, 0.5, 0.75))
        self.assertEqual(self.limiter.available("user", 0), 0.5)

    def test_keys_are_independent_and_use_overrides(self) -> None:
        self.limiter.try_acquire("user", 0, cost=4)
        self.assertEqual(self.limiter.available("other", 0), 4.0)
        self.assertEqual(self.limiter.config_for("vip"), BucketConfig(10, 5))
        self.assertEqual(self.limiter.try_acquire("vip", 0, cost=10).remaining, 0.0)
        self.assertEqual(self.limiter.wait_time("vip", 0, cost=10), 2.0)

    def test_snapshot_sorted_and_capped(self) -> None:
        for key in ["b", "vip", "a"]:
            self.limiter.try_acquire(key, 0, cost=1)
        self.assertEqual(self.limiter.snapshot(1), [("a", 4.0), ("b", 4.0), ("vip", 10.0)])

    def test_time_must_not_go_backwards_per_key(self) -> None:
        self.limiter.try_acquire("user", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("user", 4)
        self.assertTrue(self.limiter.try_acquire("other", 4).allowed)

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("user", 0, cost=5)
        self.assertTrue(self.limiter.try_acquire("vip", 0, cost=5).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        for bad_key in ["", " user", "user\n", "us\ter", None, 1]:
            with self.subTest(key=bad_key), self.assertRaises(ValueError):
                self.limiter.try_acquire(bad_key, 0)  # type: ignore[arg-type]
        for bad in BAD_NUMBERS:
            with self.subTest(now=bad), self.assertRaises(ValueError):
                self.limiter.try_acquire("user", bad)  # type: ignore[arg-type]
        for bad in [*BAD_NUMBERS, 0, -1]:
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                self.limiter.try_acquire("user", 0, cost=bad)  # type: ignore[arg-type]
        self.assertEqual(self.limiter.snapshot(0), [])

    def test_rejects_invalid_construction(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"vip": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {"": BucketConfig(1, 1)})


if __name__ == "__main__":
    unittest.main()
