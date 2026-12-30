import math
import unittest

from repo_ready.d30a_token_bucket_241 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill,
    wait_time,
)

BAD_NUMBERS = [True, None, "1", [1]]
NON_FINITE = [math.nan, math.inf, -math.inf, 10**400]


class TestBucketConfig(unittest.TestCase):
    def test_accepts_ints_and_floats(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=0.5)
        self.assertEqual(config.capacity, 5)
        self.assertEqual(config.refill_rate, 0.5)

    def test_rejects_non_positive(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_finite(self) -> None:
        for value in NON_FINITE:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=value, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=value)

    def test_rejects_non_numbers(self) -> None:
        for value in BAD_NUMBERS:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=value, refill_rate=1)
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=1, refill_rate=value)


class TestBucketState(unittest.TestCase):
    def test_zero_is_allowed(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0), BucketState(0, 0))

    def test_rejects_negative_and_non_finite(self) -> None:
        for value in [-1, -0.001, *NON_FINITE]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketState(tokens=value, updated_at=0)
                with self.assertRaises(ValueError):
                    BucketState(tokens=0, updated_at=value)

    def test_rejects_non_numbers(self) -> None:
        for value in BAD_NUMBERS:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketState(tokens=value, updated_at=0)


class TestRefill(unittest.TestCase):
    config = BucketConfig(capacity=10, refill_rate=2)

    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=3), self.config, 5.5)
        self.assertEqual(state, BucketState(tokens=6, updated_at=5.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=9, updated_at=0), self.config, 100)
        self.assertEqual(state.tokens, 10)

    def test_same_time_is_noop(self) -> None:
        state = BucketState(tokens=4, updated_at=7)
        self.assertEqual(refill(state, self.config, 7), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=4, updated_at=7), self.config, 6.999)

    def test_rejects_bad_now(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        for value in [-1, *NON_FINITE]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    refill(state, self.config, value)
        with self.assertRaises(TypeError):
            refill(state, self.config, "1")


class TestWaitTime(unittest.TestCase):
    config = BucketConfig(capacity=8, refill_rate=4)

    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time(3, 3, self.config), 0.0)
        self.assertEqual(wait_time(8, 1, self.config), 0.0)

    def test_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time(0, 8, self.config), 2.0)
        self.assertEqual(wait_time(1, 3, self.config), 0.5)

    def test_rejects_cost_outside_limits(self) -> None:
        for cost in [0, -1, 8.5, *NON_FINITE]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    wait_time(0, cost, self.config)
        with self.assertRaises(TypeError):
            wait_time(0, True, self.config)

    def test_rejects_tokens_outside_limits(self) -> None:
        for tokens in [-1, 9, math.nan]:
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    wait_time(tokens, 1, self.config)


class TestLimiterAcquire(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))

    def test_new_key_starts_full_and_allows_burst(self) -> None:
        results = [self.limiter.acquire("a", now=0).allowed for _ in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_decision_fields(self) -> None:
        self.assertEqual(
            self.limiter.acquire("a", now=0, cost=2),
            Decision(key="a", allowed=True, tokens_remaining=1, wait_seconds=0.0),
        )
        self.assertEqual(
            self.limiter.acquire("a", now=0, cost=3),
            Decision(key="a", allowed=False, tokens_remaining=1, wait_seconds=2.0),
        )

    def test_refills_over_time(self) -> None:
        self.limiter.acquire("a", now=0, cost=3)
        self.assertFalse(self.limiter.acquire("a", now=0.5).allowed)
        self.assertTrue(self.limiter.acquire("a", now=1).allowed)
        self.assertEqual(self.limiter.peek("a", now=1), 0)
        self.assertEqual(self.limiter.peek("a", now=100), 3)

    def test_exact_capacity_cost_is_allowed(self) -> None:
        self.assertTrue(self.limiter.acquire("a", now=0, cost=3).allowed)

    def test_keys_are_independent(self) -> None:
        self.limiter.acquire("a", now=0, cost=3)
        self.assertTrue(self.limiter.acquire("b", now=0, cost=3).allowed)
        self.assertEqual(self.limiter.peek("a", now=0), 0)

    def test_overrides_apply_per_key(self) -> None:
        limiter = TokenBucketLimiter(
            BucketConfig(capacity=1, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=5, refill_rate=10)},
        )
        self.assertTrue(limiter.acquire("vip", now=0, cost=5).allowed)
        self.assertEqual(limiter.wait_time("vip", now=0, cost=5), 0.5)
        with self.assertRaises(ValueError):
            limiter.acquire("other", now=0, cost=2)

    def test_denied_attempt_still_advances_clock(self) -> None:
        self.limiter.acquire("a", now=0, cost=3)
        self.limiter.acquire("a", now=2, cost=3)
        with self.assertRaises(ValueError):
            self.limiter.acquire("a", now=1)

    def test_time_going_backwards_is_rejected(self) -> None:
        self.limiter.acquire("a", now=5)
        with self.assertRaises(ValueError):
            self.limiter.acquire("a", now=4)
        with self.assertRaises(ValueError):
            self.limiter.peek("a", now=4)

    def test_peek_and_wait_time_do_not_consume(self) -> None:
        self.assertEqual(self.limiter.peek("a", now=0), 3)
        self.assertEqual(self.limiter.wait_time("a", now=0, cost=3), 0.0)
        self.assertEqual(self.limiter.keys(), [])

    def test_wait_time_after_drain(self) -> None:
        self.limiter.acquire("a", now=10, cost=3)
        self.assertEqual(self.limiter.wait_time("a", now=10, cost=2), 2.0)
        self.assertEqual(self.limiter.wait_time("a", now=11.5, cost=2), 0.5)

    def test_rejects_invalid_cost(self) -> None:
        for cost in [0, -1, 3.5, math.nan, math.inf]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    self.limiter.acquire("a", now=0, cost=cost)
        for cost in [True, "1", None]:
            with self.subTest(cost=cost):
                with self.assertRaises(TypeError):
                    self.limiter.acquire("a", now=0, cost=cost)
        self.assertEqual(self.limiter.keys(), [])

    def test_rejects_invalid_now(self) -> None:
        for now in [-1, math.nan, math.inf]:
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    self.limiter.acquire("a", now=now)
        with self.assertRaises(TypeError):
            self.limiter.acquire("a", now="0")

    def test_rejects_invalid_keys(self) -> None:
        for key in ["", " ", " a", "a ", "a\n"]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    self.limiter.acquire(key, now=0)
        for key in [None, 1, b"a"]:
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    self.limiter.acquire(key, now=0)


class TestLimiterConstruction(unittest.TestCase):
    def test_rejects_bad_default(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})

    def test_rejects_bad_overrides(self) -> None:
        default = BucketConfig(capacity=1, refill_rate=1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter(default, overrides=[("a", default)])
        with self.assertRaises(TypeError):
            TokenBucketLimiter(default, overrides={"a": (1, 1)})
        with self.assertRaises(ValueError):
            TokenBucketLimiter(default, overrides={"": default})

    def test_empty_overrides(self) -> None:
        default = BucketConfig(capacity=1, refill_rate=1)
        limiter = TokenBucketLimiter(default, overrides={})
        self.assertEqual(limiter.config_for("x"), default)


class TestSnapshotRestore(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=4, refill_rate=1))

    def test_empty_snapshot(self) -> None:
        self.assertEqual(self.limiter.snapshot(), [])

    def test_snapshot_is_sorted_by_key(self) -> None:
        for key in ["zeta", "alpha", "mid"]:
            self.limiter.acquire(key, now=1)
        self.assertEqual(
            [record["key"] for record in self.limiter.snapshot()],
            ["alpha", "mid", "zeta"],
        )
        self.assertEqual(self.limiter.keys(), ["alpha", "mid", "zeta"])

    def test_round_trip(self) -> None:
        self.limiter.acquire("a", now=2, cost=3)
        self.limiter.acquire("b", now=3)
        records = self.limiter.snapshot()
        self.assertEqual(
            records,
            [
                {"key": "a", "tokens": 1, "updated_at": 2},
                {"key": "b", "tokens": 3, "updated_at": 3},
            ],
        )
        other = TokenBucketLimiter(BucketConfig(capacity=4, refill_rate=1))
        other.restore(records)
        self.assertEqual(other.snapshot(), records)
        self.assertEqual(other.peek("a", now=4), 3)

    def test_restore_empty_clears_state(self) -> None:
        self.limiter.acquire("a", now=0)
        self.limiter.restore([])
        self.assertEqual(self.limiter.snapshot(), [])

    def test_malformed_records_are_rejected_atomically(self) -> None:
        self.limiter.acquire("keep", now=0)
        before = self.limiter.snapshot()
        good = {"key": "a", "tokens": 1, "updated_at": 0}
        cases = [
            ([good, {"key": "b", "tokens": 1}], ValueError),
            ([{**good, "extra": 1}], ValueError),
            ([good, dict(good)], ValueError),
            ([{**good, "tokens": 5}], ValueError),
            ([{**good, "tokens": -1}], ValueError),
            ([{**good, "tokens": math.nan}], ValueError),
            ([{**good, "updated_at": -1}], ValueError),
            ([{**good, "key": ""}], ValueError),
            ([{**good, "key": 7}], TypeError),
            ([{**good, "tokens": "1"}], TypeError),
            ([good, ("b", 1, 0)], TypeError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                with self.assertRaises(error):
                    self.limiter.restore(records)
                self.assertEqual(self.limiter.snapshot(), before)

    def test_restore_rejects_non_iterable_of_mappings(self) -> None:
        for records in ["abc", b"abc", {"key": "a", "tokens": 1, "updated_at": 0}]:
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    self.limiter.restore(records)

    def test_restore_checks_override_ceiling(self) -> None:
        limiter = TokenBucketLimiter(
            BucketConfig(capacity=1, refill_rate=1),
            overrides={"big": BucketConfig(capacity=10, refill_rate=1)},
        )
        limiter.restore([{"key": "big", "tokens": 10, "updated_at": 0}])
        with self.assertRaises(ValueError):
            limiter.restore([{"key": "small", "tokens": 2, "updated_at": 0}])


if __name__ == "__main__":
    unittest.main()
