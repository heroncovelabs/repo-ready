import math
import unittest

from repo_ready.d28f_token_bucket_021 import (
    BucketConfig,
    BucketSnapshot,
    BucketState,
    Decision,
    TokenBucketLimiter,
    parse_bucket_configs,
    refill,
    wait_time,
)


class TestBucketConfig(unittest.TestCase):
    def test_normalises_to_float(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(config, BucketConfig(capacity=5.0, refill_rate=2.0))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_non_positive_and_non_finite(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5),
                               (math.inf, 1), (1, math.nan)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_numbers(self) -> None:
        for capacity in [True, "5", None]:
            with self.subTest(capacity=capacity):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=capacity, refill_rate=1)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_allows_zero(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0).tokens, 0.0)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=0, updated_at=-1)


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=0), self.config, 2.5)
        self.assertEqual(state, BucketState(tokens=6.0, updated_at=2.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=9, updated_at=0), self.config, 100)
        self.assertEqual(state.tokens, 10.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(tokens=3, updated_at=4)
        self.assertEqual(refill(state, self.config, 4), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=3, updated_at=4), self.config, 3.5)


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=4, refill_rate=0.5)

    def test_zero_when_available(self) -> None:
        state = BucketState(tokens=4, updated_at=0)
        self.assertEqual(wait_time(state, self.config, 0, cost=4), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertEqual(wait_time(state, self.config, 0), 2.0)
        self.assertEqual(wait_time(state, self.config, 1, cost=3), 5.0)

    def test_rejects_cost_above_ceiling(self) -> None:
        state = BucketState(tokens=4, updated_at=0)
        with self.assertRaises(ValueError):
            wait_time(state, self.config, 0, cost=4.5)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(tokens=4, updated_at=0)
        with self.assertRaises(ValueError):
            wait_time(state, self.config, 0, cost=0)
        with self.assertRaises(TypeError):
            wait_time(state, self.config, 0, cost="1")  # type: ignore[arg-type]


class TestParseBucketConfigs(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_bucket_configs([]), {})

    def test_sorted_by_key(self) -> None:
        configs = parse_bucket_configs(
            [
                {"key": "zeta", "capacity": 1, "refill_rate": 1},
                {"key": "alpha", "capacity": 3, "refill_rate": 0.5},
            ]
        )
        self.assertEqual(list(configs), ["alpha", "zeta"])
        self.assertEqual(configs["alpha"], BucketConfig(3, 0.5))

    def test_malformed_records(self) -> None:
        cases = [
            (["not a mapping"], TypeError),
            ([{"key": "a", "capacity": 1}], ValueError),
            ([{"key": "a", "capacity": 1, "refill_rate": 1, "x": 0}], ValueError),
            ([{"key": "", "capacity": 1, "refill_rate": 1}], ValueError),
            ([{"key": 7, "capacity": 1, "refill_rate": 1}], TypeError),
            ([{"key": "a", "capacity": "1", "refill_rate": 1}], TypeError),
            ([{"key": "a", "capacity": 0, "refill_rate": 1}], ValueError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(error, "record 0"):
                    parse_bucket_configs(records)  # type: ignore[arg-type]

    def test_duplicate_key(self) -> None:
        record = {"key": "a", "capacity": 1, "refill_rate": 1}
        with self.assertRaisesRegex(ValueError, "record 1: duplicate key"):
            parse_bucket_configs([record, record])


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(
            BucketConfig(capacity=3, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=10, refill_rate=5)},
        )

    def test_new_key_starts_full(self) -> None:
        self.assertEqual(self.limiter.tokens("user", 0), 3.0)
        self.assertEqual(self.limiter.tokens("vip", 0), 10.0)

    def test_burst_then_deny_with_retry_after(self) -> None:
        for expected in (2.0, 1.0, 0.0):
            decision = self.limiter.try_acquire("user", 0)
            self.assertEqual(decision, Decision("user", True, expected, 0.0))
        self.assertEqual(
            self.limiter.try_acquire("user", 0.25),
            Decision("user", False, 0.25, 0.75),
        )
        self.assertTrue(self.limiter.try_acquire("user", 1.0).allowed)

    def test_denied_request_spends_nothing(self) -> None:
        self.limiter.try_acquire("user", 0, cost=3)
        self.limiter.try_acquire("user", 0.5, cost=2)
        self.assertEqual(self.limiter.tokens("user", 0.5), 0.5)

    def test_keys_are_independent(self) -> None:
        self.limiter.try_acquire("a", 0, cost=3)
        self.assertEqual(self.limiter.tokens("b", 0), 3.0)
        self.assertEqual(self.limiter.tokens("a", 0), 0.0)

    def test_wait_time(self) -> None:
        self.limiter.try_acquire("user", 0, cost=3)
        self.assertEqual(self.limiter.wait_time("user", 1, cost=2), 1.0)
        self.assertEqual(self.limiter.wait_time("user", 5, cost=3), 0.0)

    def test_refill_capped_at_ceiling(self) -> None:
        self.limiter.try_acquire("vip", 0, cost=10)
        self.assertEqual(self.limiter.tokens("vip", 1000), 10.0)

    def test_cost_equal_to_ceiling_allowed(self) -> None:
        self.assertTrue(self.limiter.try_acquire("vip", 0, cost=10).allowed)

    def test_cost_above_ceiling_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("user", 0, cost=4)
        with self.assertRaises(ValueError):
            self.limiter.wait_time("user", 0, cost=4)
        self.assertEqual(self.limiter.keys(), ())

    def test_keys_and_snapshot_sorted(self) -> None:
        self.assertEqual(self.limiter.snapshot(0), ())
        for key in ("vip", "beta", "alpha"):
            self.limiter.try_acquire(key, 0)
        self.assertEqual(self.limiter.keys(), ("alpha", "beta", "vip"))
        self.assertEqual(
            self.limiter.snapshot(2),
            (
                BucketSnapshot("alpha", 3.0, 3.0),
                BucketSnapshot("beta", 3.0, 3.0),
                BucketSnapshot("vip", 10.0, 10.0),
            ),
        )

    def test_rejects_time_going_backwards(self) -> None:
        self.limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("b", 4)
        with self.assertRaises(ValueError):
            self.limiter.snapshot(4)

    def test_rejects_invalid_keys_and_times(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("", 0)
        with self.assertRaises(TypeError):
            self.limiter.try_acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.limiter.tokens("a", math.nan)
        with self.assertRaises(TypeError):
            self.limiter.tokens("a", None)  # type: ignore[arg-type]

    def test_rejects_invalid_configs(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter((3, 1))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(1, 1), {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketConfig(1, 1), {"": BucketConfig(1, 1)})

    def test_deterministic_replay(self) -> None:
        def run() -> list[Decision]:
            limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=0.5))
            return [
                limiter.try_acquire(key, now)
                for now, key in [(0, "a"), (0, "a"), (0, "a"), (1, "b"), (2, "a")]
            ]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
