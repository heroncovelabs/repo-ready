import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_051 import (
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
    def test_coerces_to_float_and_is_frozen(self) -> None:
        self.assertEqual(CONFIG.capacity, 4.0)
        self.assertIsInstance(CONFIG.capacity, float)
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 8  # type: ignore[misc]

    def test_rejects_non_positive_values(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_finite_values(self) -> None:
        for bad in (math.inf, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)

    def test_rejects_wrong_types(self) -> None:
        for bad in ("4", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_accepts_zero_boundaries(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertEqual((state.tokens, state.updated_at), (0.0, 0.0))

    def test_rejects_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=-0.5)


class TestRefill(unittest.TestCase):
    def test_adds_elapsed_tokens(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 10.5)
        self.assertEqual(state, BucketState(tokens=2.0, updated_at=10.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=3, updated_at=0), CONFIG, 100)
        self.assertEqual(state.tokens, 4.0)

    def test_zero_elapsed_is_identity(self) -> None:
        state = BucketState(tokens=1.5, updated_at=3)
        self.assertEqual(refill(state, CONFIG, 3), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=5), CONFIG, 4)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        state = BucketState(tokens=2, updated_at=0)
        self.assertEqual(wait_time(state, CONFIG, 2, 0), 0.0)

    def test_estimates_deficit_over_rate(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertEqual(wait_time(state, CONFIG, 3, 0), 1.5)
        self.assertEqual(wait_time(state, CONFIG, 3, 1), 0.5)

    def test_rejects_invalid_costs(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        for bad in (0, -1, 4.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_time(state, CONFIG, bad, 0)
        with self.assertRaises(TypeError):
            wait_time(state, CONFIG, "1", 0)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full_and_allows_burst(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        decisions = [limiter.try_acquire("a", 0) for _ in range(5)]
        self.assertEqual([d.allowed for d in decisions], [True] * 4 + [False])
        self.assertEqual(decisions[3].tokens_remaining, 0.0)
        self.assertEqual(decisions[4].retry_after, 0.5)

    def test_refills_between_calls(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertTrue(limiter.try_acquire("a", 0, cost=4).allowed)
        self.assertFalse(limiter.try_acquire("a", 0.5, cost=2).allowed)
        decision = limiter.try_acquire("a", 1, cost=2)
        self.assertEqual(
            decision,
            Decision(
                key="a",
                at=1.0,
                cost=2.0,
                allowed=True,
                tokens_remaining=0.0,
                retry_after=0.0,
            ),
        )

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=4)
        self.assertTrue(limiter.try_acquire("b", 0, cost=4).allowed)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)

    def test_wait_time_does_not_mutate(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.wait_time("a", 0, cost=4), 0.0)
        limiter.try_acquire("a", 0, cost=4)
        self.assertEqual(limiter.wait_time("a", 0.5, cost=4), 1.5)
        self.assertEqual(limiter.wait_time("a", 0.5, cost=4), 1.5)
        self.assertEqual(limiter.snapshot(0.5), [("a", 1.0)])

    def test_snapshot_is_sorted_and_refilled(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.snapshot(0), [])
        limiter.try_acquire("zeta", 0, cost=4)
        limiter.try_acquire("alpha", 0, cost=1)
        self.assertEqual(limiter.snapshot(1), [("alpha", 4.0), ("zeta", 2.0)])

    def test_rejects_invalid_arguments(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        with self.assertRaises(ValueError):
            limiter.try_acquire("", 0)
        with self.assertRaises(TypeError):
            limiter.try_acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", -1)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=5)
        limiter.try_acquire("a", 2)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 1)

    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate(CONFIG, []), [])

    def test_orders_by_time_then_input_position(self) -> None:
        records = [
            {"key": "b", "at": 1},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "a", "at": 1, "cost": 2},
            {"key": "c", "at": 0},
        ]
        decisions = simulate(CONFIG, records)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("a", 0.0, True), ("c", 0.0, True), ("b", 1.0, True), ("a", 1.0, True)],
        )

    def test_reports_denials_with_retry_after(self) -> None:
        records = [{"key": "a", "at": 0, "cost": 4}, {"key": "a", "at": 0.25}]
        denied = simulate(CONFIG, records)[1]
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.5)
        self.assertEqual(denied.retry_after, 0.25)

    def test_is_deterministic(self) -> None:
        records = [{"key": k, "at": t} for t in range(3) for k in ("y", "x")]
        self.assertEqual(simulate(CONFIG, records), simulate(CONFIG, records))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ["not a mapping"],
            [{"at": 0}],
            [{"key": "a"}],
            [{"key": "", "at": 0}],
            [{"key": "a", "at": "0"}],
            [{"key": "a", "at": -1}],
            [{"key": "a", "at": 0, "cost": 0}],
            [{"key": "a", "at": 0, "cost": 5}],
            [{"key": "a", "at": 0}, {"key": None, "at": 0}],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    simulate(CONFIG, records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1"):
            simulate(CONFIG, [{"key": "a", "at": 0}, {"key": "a", "at": math.nan}])


if __name__ == "__main__":
    unittest.main()
