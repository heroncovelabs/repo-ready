import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_token_bucket_151 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    estimate_wait,
    parse_bucket_configs,
    refill,
)

BAD_NUMBERS = (True, False, None, "1", float("nan"), float("inf"), float("-inf"), [1])


class TestBucketConfig(unittest.TestCase):
    def test_coerces_ints_to_floats(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=2)
        self.assertEqual(config, BucketConfig(capacity=10.0, refill_rate=2.0))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_positive_and_malformed(self) -> None:
        for bad in (0, -1, -0.5, *BAD_NUMBERS):
            with self.subTest(field="capacity", bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
            with self.subTest(field="refill_rate", bad=bad), self.assertRaises(ValueError):
                BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            BucketConfig(capacity=1, refill_rate=1).capacity = 2  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_rejects_negative_or_malformed_tokens(self) -> None:
        for bad in (-0.25, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=bad, updated_at=0)  # type: ignore[arg-type]

    def test_rejects_malformed_timestamp(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketState(tokens=0, updated_at=bad)  # type: ignore[arg-type]

    def test_allows_zero_and_negative_epoch(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=-5).updated_at, -5.0)


class TestRefill(unittest.TestCase):
    CONFIG = BucketConfig(capacity=4, refill_rate=0.5)

    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), self.CONFIG, 12)
        self.assertEqual(state, BucketState(tokens=2.0, updated_at=12.0))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=3, updated_at=0), self.CONFIG, 100)
        self.assertEqual(state.tokens, 4.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=1.5, updated_at=3)
        self.assertEqual(refill(state, self.CONFIG, 3), state)

    def test_time_must_not_go_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=10), self.CONFIG, 9.5)

    def test_rejects_malformed_now(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                refill(BucketState(tokens=1, updated_at=0), self.CONFIG, bad)  # type: ignore[arg-type]


class TestEstimateWait(unittest.TestCase):
    CONFIG = BucketConfig(capacity=4, refill_rate=2)

    def test_zero_when_affordable(self) -> None:
        self.assertEqual(estimate_wait(4, 4, self.CONFIG), 0.0)
        self.assertEqual(estimate_wait(1, 1, self.CONFIG), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(estimate_wait(0, 1, self.CONFIG), 0.5)
        self.assertEqual(estimate_wait(1, 4, self.CONFIG), 1.5)

    def test_rejects_cost_out_of_range(self) -> None:
        for bad in (0, -1, 4.5, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                estimate_wait(0, bad, self.CONFIG)  # type: ignore[arg-type]

    def test_rejects_tokens_out_of_range(self) -> None:
        for bad in (-0.5, 4.5, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                estimate_wait(bad, 1, self.CONFIG)  # type: ignore[arg-type]


class TestParseBucketConfigs(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})

    def test_parses_and_sorts_by_key(self) -> None:
        records = (
            {"key": "upload", "capacity": 2, "refill_rate": 0.25},
            {"key": "api", "capacity": 10, "refill_rate": 5},
        )
        configs = parse_bucket_configs(iter(records))
        self.assertEqual(list(configs), ["api", "upload"])
        self.assertEqual(configs["upload"], BucketConfig(capacity=2, refill_rate=0.25))

    def test_rejects_malformed_records(self) -> None:
        for record in (
            "api",
            None,
            {"key": "api", "capacity": 1},
            {"key": "api", "capacity": 1, "refill_rate": 1, "burst": 2},
            {"key": "", "capacity": 1, "refill_rate": 1},
            {"key": "   ", "capacity": 1, "refill_rate": 1},
            {"key": " api", "capacity": 1, "refill_rate": 1},
            {"key": "api\n", "capacity": 1, "refill_rate": 1},
            {"key": 7, "capacity": 1, "refill_rate": 1},
            {"key": "api", "capacity": "1", "refill_rate": 1},
            {"key": "api", "capacity": 1, "refill_rate": 0},
            {"key": "api", "capacity": True, "refill_rate": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_bucket_configs([record])  # type: ignore[list-item]

    def test_rejects_duplicate_keys(self) -> None:
        record = {"key": "api", "capacity": 1, "refill_rate": 1}
        with self.assertRaises(ValueError):
            parse_bucket_configs([record, dict(record)])


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(
            BucketConfig(capacity=2, refill_rate=1),
            {"bulk": BucketConfig(capacity=5, refill_rate=0.5)},
        )

    def test_new_bucket_starts_full_and_bursts(self) -> None:
        self.assertEqual(self.limiter.acquire("a", 0), Decision("a", True, 1.0, 0.0))
        self.assertEqual(self.limiter.acquire("a", 0), Decision("a", True, 0.0, 0.0))
        self.assertEqual(self.limiter.acquire("a", 0), Decision("a", False, 0.0, 1.0))

    def test_refills_over_time(self) -> None:
        self.limiter.acquire("a", 0, cost=2)
        self.assertEqual(self.limiter.acquire("a", 0.5), Decision("a", False, 0.5, 0.5))
        self.assertEqual(self.limiter.acquire("a", 1), Decision("a", True, 0.0, 0.0))

    def test_refill_never_exceeds_ceiling(self) -> None:
        self.limiter.acquire("a", 0)
        self.assertEqual(self.limiter.peek("a", 1000).tokens, 2.0)

    def test_keys_are_independent_and_use_overrides(self) -> None:
        self.limiter.acquire("a", 0, cost=2)
        self.assertEqual(self.limiter.acquire("bulk", 0, cost=5), Decision("bulk", True, 0.0, 0.0))
        self.assertEqual(self.limiter.acquire("b", 0), Decision("b", True, 1.0, 0.0))
        self.assertEqual(self.limiter.wait_time("bulk", 0, cost=1), 2.0)
        self.assertEqual(self.limiter.config_for("bulk").capacity, 5.0)
        self.assertEqual(self.limiter.config_for("other").capacity, 2.0)

    def test_wait_time_and_peek_do_not_spend(self) -> None:
        self.assertEqual(self.limiter.wait_time("a", 0, cost=2), 0.0)
        self.assertEqual(self.limiter.peek("a", 0).tokens, 2.0)
        self.assertEqual(self.limiter.snapshot(), [])

    def test_wait_estimate_is_honoured(self) -> None:
        self.limiter.acquire("a", 0, cost=2)
        wait = self.limiter.wait_time("a", 0, cost=1.5)
        self.assertEqual(wait, 1.5)
        self.assertFalse(self.limiter.acquire("a", 1.25, cost=1.5).allowed)
        self.assertTrue(self.limiter.acquire("a", wait, cost=1.5).allowed)

    def test_snapshot_is_sorted_by_key(self) -> None:
        for key in ("zeta", "alpha", "bulk"):
            self.limiter.acquire(key, 1)
        self.assertEqual(
            self.limiter.snapshot(),
            [
                ("alpha", BucketState(tokens=1, updated_at=1)),
                ("bulk", BucketState(tokens=4, updated_at=1)),
                ("zeta", BucketState(tokens=1, updated_at=1)),
            ],
        )

    def test_deterministic_replay(self) -> None:
        events = [("a", 0.0, 1), ("b", 0.0, 2), ("a", 0.25, 2), ("b", 1.5, 1), ("a", 3.0, 2)]

        def run() -> list[Decision]:
            limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))
            return [limiter.acquire(key, now, cost) for key, now, cost in events]

        self.assertEqual(run(), run())
        self.assertEqual([d.allowed for d in run()], [True, True, False, True, True])

    def test_time_must_not_go_backwards(self) -> None:
        self.limiter.acquire("a", 10)
        with self.assertRaises(ValueError):
            self.limiter.acquire("a", 9)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("a", 9)

    def test_rejects_invalid_cost(self) -> None:
        for bad in (0, -1, 2.5, *BAD_NUMBERS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.limiter.acquire("a", 0, cost=bad)  # type: ignore[arg-type]
        self.assertEqual(self.limiter.snapshot(), [])

    def test_cost_at_ceiling_is_allowed(self) -> None:
        self.assertTrue(self.limiter.acquire("bulk", 0, cost=5).allowed)

    def test_rejects_invalid_keys(self) -> None:
        for bad in ("", "  ", " a", "a\n", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.limiter.acquire(bad, 0)  # type: ignore[arg-type]

    def test_rejects_invalid_now(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.limiter.acquire("a", bad)  # type: ignore[arg-type]

    def test_rejects_invalid_construction(self) -> None:
        config = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(config, {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(config, {"": config})

    def test_accepts_parsed_overrides(self) -> None:
        overrides = parse_bucket_configs([{"key": "api", "capacity": 3, "refill_rate": 1}])
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=1), overrides)
        self.assertEqual(limiter.acquire("api", 0, cost=3), Decision("api", True, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
