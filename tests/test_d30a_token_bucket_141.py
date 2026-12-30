import math
import unittest

from repo_ready.d30a_token_bucket_141 import (
    MAX_KEY_LENGTH,
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    refill,
    try_acquire,
    validate_key,
    wait_time,
)


class TestBucketConfig(unittest.TestCase):
    def test_accepts_ints_and_floats(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=0.5)
        self.assertEqual(config.capacity, 5.0)
        self.assertIsInstance(config.capacity, float)
        self.assertEqual(config.refill_rate, 0.5)

    def test_rejects_invalid_values(self) -> None:
        bad = [0, -1, math.inf, math.nan]
        for value in bad:
            with self.subTest(capacity=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=value, refill_rate=1)
            with self.subTest(refill_rate=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=value)

    def test_rejects_non_numbers(self) -> None:
        for value in [True, "5", None, [5]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=value, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, refill_rate=value)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_zero_tokens_and_negative_time_allowed(self) -> None:
        state = BucketState(tokens=0, updated_at=-3)
        self.assertEqual(state, BucketState(0.0, -3.0))

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.5, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=math.inf, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=math.nan)
        with self.assertRaises(TypeError):
            BucketState(tokens=False, updated_at=0)  # type: ignore[arg-type]


class TestValidateKey(unittest.TestCase):
    def test_accepts_valid_keys(self) -> None:
        for key in ["a", "user:42", "x" * MAX_KEY_LENGTH]:
            with self.subTest(key=key):
                self.assertEqual(validate_key(key), key)

    def test_rejects_malformed_keys(self) -> None:
        for key in [
            "",
            " ",
            "a b",
            "a\n",
            "\ta",
            "a\x00",
            "\x7f",
            "x" * (MAX_KEY_LENGTH + 1),
        ]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate_key(key)
        with self.assertRaises(TypeError):
            validate_key(42)


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_refills_linearly(self) -> None:
        state = refill(self.config, BucketState(1, 0), 2.5)
        self.assertEqual(state, BucketState(6, 2.5))

    def test_caps_at_capacity(self) -> None:
        state = refill(self.config, BucketState(9, 0), 100)
        self.assertEqual(state.tokens, 10.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(3, 4)
        self.assertEqual(refill(self.config, state, 4), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(self.config, BucketState(3, 4), 3.999)

    def test_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            refill(self.config, BucketState(3, 4), "5")
        with self.assertRaises(ValueError):
            refill(self.config, BucketState(3, 4), math.inf)


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_tokens_available(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(1, 0), 0), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(0, 0), 0, cost=3), 6.0)
        self.assertEqual(wait_time(self.config, BucketState(0, 0), 2, cost=3), 4.0)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        self.assertEqual(wait_time(self.config, BucketState(0, 0), 0, cost=4), 8.0)

    def test_rejects_invalid_cost(self) -> None:
        for cost in [0, -1, 4.25, math.inf, math.nan]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    wait_time(self.config, BucketState(0, 0), 0, cost=cost)
        with self.assertRaises(TypeError):
            wait_time(self.config, BucketState(0, 0), 0, cost=True)


class TestTryAcquireFunction(unittest.TestCase):
    config = BucketConfig(capacity=2, refill_rate=1)

    def test_allowed_consumes_tokens(self) -> None:
        result, state = try_acquire(self.config, BucketState(2, 0), 0)
        self.assertEqual(result, AcquireResult(True, 1.0, 0.0))
        self.assertEqual(state, BucketState(1, 0))

    def test_denied_consumes_nothing_but_advances_time(self) -> None:
        result, state = try_acquire(self.config, BucketState(0, 0), 0.25, cost=1)
        self.assertEqual(result, AcquireResult(False, 0.25, 0.75))
        self.assertEqual(state, BucketState(0.25, 0.25))

    def test_exact_boundary_is_allowed(self) -> None:
        result, state = try_acquire(self.config, BucketState(0, 0), 1)
        self.assertTrue(result.allowed)
        self.assertEqual(state.tokens, 0.0)


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(
            BucketConfig(capacity=3, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=10, refill_rate=5)},
        )

    def test_new_key_starts_full_and_bursts_to_ceiling(self) -> None:
        results = [self.limiter.try_acquire("a", 0).allowed for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])
        self.assertEqual(self.limiter.wait_time("a", 0), 1.0)

    def test_keys_are_independent(self) -> None:
        self.limiter.try_acquire("a", 0, cost=3)
        self.assertEqual(self.limiter.tokens("a", 0), 0.0)
        self.assertEqual(self.limiter.tokens("b", 0), 3.0)

    def test_override_config(self) -> None:
        self.assertEqual(self.limiter.config_for("vip").capacity, 10.0)
        self.assertTrue(self.limiter.try_acquire("vip", 0, cost=10).allowed)
        self.assertEqual(self.limiter.tokens("vip", 1), 5.0)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 0, cost=10)

    def test_refill_over_time(self) -> None:
        self.limiter.try_acquire("a", 10, cost=3)
        self.assertEqual(self.limiter.tokens("a", 11.5), 1.5)
        self.assertEqual(self.limiter.tokens("a", 100), 3.0)
        self.assertEqual(self.limiter.wait_time("a", 11, cost=2), 1.0)

    def test_denied_result_reports_retry_after(self) -> None:
        self.limiter.try_acquire("a", 0, cost=3)
        result = self.limiter.try_acquire("a", 0.5, cost=2)
        self.assertEqual(result, AcquireResult(False, 0.5, 1.5))

    def test_time_must_not_go_backwards_per_key(self) -> None:
        self.limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 4)
        self.assertTrue(self.limiter.try_acquire("b", 4).allowed)

    def test_query_does_not_track_key(self) -> None:
        self.assertEqual(self.limiter.wait_time("ghost", 0), 0.0)
        self.assertEqual(self.limiter.tokens("ghost", 0), 3.0)
        self.assertEqual(self.limiter.keys(), [])

    def test_empty_limiter(self) -> None:
        self.assertEqual(self.limiter.keys(), [])
        self.assertEqual(self.limiter.export_records(), [])

    def test_keys_and_export_sorted(self) -> None:
        for key in ["zeta", "alpha", "mid"]:
            self.limiter.try_acquire(key, 1)
        self.assertEqual(self.limiter.keys(), ["alpha", "mid", "zeta"])
        self.assertEqual(
            self.limiter.export_records(),
            [
                {"key": "alpha", "tokens": 2.0, "updated_at": 1.0},
                {"key": "mid", "tokens": 2.0, "updated_at": 1.0},
                {"key": "zeta", "tokens": 2.0, "updated_at": 1.0},
            ],
        )

    def test_rejects_invalid_key_and_now(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("bad key", 0)
        with self.assertRaises(TypeError):
            self.limiter.try_acquire(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.limiter.try_acquire("a", None)
        with self.assertRaises(ValueError):
            self.limiter.tokens("a", math.nan)
        self.assertEqual(self.limiter.keys(), [])

    def test_rejects_invalid_constructor_args(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        config = BucketConfig(1, 1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter(config, {"a": 5})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(config, [("a", config)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(config, {"": config})


class TestFromRecords(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=2)

    def test_round_trip(self) -> None:
        limiter = TokenBucketLimiter(self.config)
        limiter.try_acquire("b", 1, cost=3)
        limiter.try_acquire("a", 2)
        restored = TokenBucketLimiter.from_records(
            self.config, limiter.export_records()
        )
        self.assertEqual(restored.export_records(), limiter.export_records())
        self.assertEqual(restored.tokens("b", 1.5), 2.0)

    def test_empty_records(self) -> None:
        limiter = TokenBucketLimiter.from_records(self.config, [])
        self.assertEqual(limiter.keys(), [])

    def test_override_capacity_applies(self) -> None:
        big = BucketConfig(capacity=8, refill_rate=1)
        records = [{"key": "vip", "tokens": 8, "updated_at": 0}]
        limiter = TokenBucketLimiter.from_records(self.config, records, {"vip": big})
        self.assertEqual(limiter.tokens("vip", 0), 8.0)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [{"key": "a", "tokens": 1}],
            [{"key": "a", "tokens": 1, "updated_at": 0, "extra": 1}],
            [{"key": "", "tokens": 1, "updated_at": 0}],
            [{"key": "a", "tokens": -1, "updated_at": 0}],
            [{"key": "a", "tokens": 5, "updated_at": 0}],
            [{"key": "a", "tokens": 1, "updated_at": math.inf}],
            [
                {"key": "a", "tokens": 1, "updated_at": 0},
                {"key": "a", "tokens": 2, "updated_at": 0},
            ],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    TokenBucketLimiter.from_records(self.config, records)

    def test_rejects_wrong_types(self) -> None:
        cases = [
            ["a"],
            [{"key": 1, "tokens": 1, "updated_at": 0}],
            [{"key": "a", "tokens": "1", "updated_at": 0}],
            [{"key": "a", "tokens": 1, "updated_at": True}],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    TokenBucketLimiter.from_records(self.config, records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
