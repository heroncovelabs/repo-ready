import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_131 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    evaluate_requests,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=5, refill_rate=2)


class TestBucketConfig(unittest.TestCase):
    def test_coerces_numbers_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=1)
        self.assertEqual(config, BucketConfig(capacity=3.0, refill_rate=1.0))
        self.assertIsInstance(config.capacity, float)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 10  # type: ignore[misc]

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
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)

    def test_rejects_non_numbers(self) -> None:
        for bad in ("5", None, True, [1]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_accepts_zero_boundaries(self) -> None:
        self.assertEqual(BucketState(tokens=0, updated_at=0), BucketState(0.0, 0.0))

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=math.inf)
        with self.assertRaises(TypeError):
            BucketState(tokens="1", updated_at=0)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_adds_tokens_at_rate(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=10), CONFIG, 11.5)
        self.assertEqual(state, BucketState(tokens=4.0, updated_at=11.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=4, updated_at=0), CONFIG, 100)
        self.assertEqual(state.tokens, 5.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = BucketState(tokens=2, updated_at=3)
        self.assertEqual(refill(state, CONFIG, 3), state)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=5), CONFIG, 4.999)

    def test_rejects_invalid_now(self) -> None:
        state = BucketState(tokens=1, updated_at=0)
        with self.assertRaises(ValueError):
            refill(state, CONFIG, math.nan)
        with self.assertRaises(TypeError):
            refill(state, CONFIG, None)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        state = BucketState(tokens=5, updated_at=0)
        self.assertEqual(wait_time(state, CONFIG, 0, cost=5), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertEqual(wait_time(state, CONFIG, 0), 0.5)
        self.assertEqual(wait_time(state, CONFIG, 0, cost=5), 2.5)

    def test_accounts_for_refill_since_update(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        self.assertAlmostEqual(wait_time(state, CONFIG, 1, cost=3), 0.5)

    def test_cost_above_capacity_is_rejected(self) -> None:
        state = BucketState(tokens=5, updated_at=0)
        with self.assertRaises(ValueError):
            wait_time(state, CONFIG, 0, cost=5.01)

    def test_rejects_non_positive_cost(self) -> None:
        state = BucketState(tokens=5, updated_at=0)
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_time(state, CONFIG, 0, cost=bad)


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.available("a", 0), 5.0)
        self.assertEqual(limiter.snapshot(), [])

    def test_burst_then_deny_with_wait_estimate(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        decisions = [limiter.try_acquire("a", 0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(decisions[-1].tokens_remaining, 0.0)
        self.assertEqual(decisions[-1].wait_seconds, 0.5)
        self.assertEqual(limiter.wait_time("a", 0), 0.5)

    def test_waiting_the_estimate_allows_request(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=3))
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        wait = limiter.try_acquire("a", 0).wait_seconds
        self.assertAlmostEqual(wait, 1 / 3)
        self.assertTrue(limiter.try_acquire("a", wait).allowed)

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=4)
        decision = limiter.try_acquire("a", 0, cost=2)
        self.assertEqual(
            decision,
            Decision(
                key="a",
                at=0.0,
                cost=2.0,
                allowed=False,
                tokens_remaining=1.0,
                wait_seconds=0.5,
            ),
        )
        self.assertEqual(limiter.available("a", 0), 1.0)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 0, cost=5)
        self.assertEqual(limiter.available("a", 0), 0.0)
        self.assertEqual(limiter.available("b", 0), 5.0)

    def test_overrides_apply_per_key(self) -> None:
        override = BucketConfig(capacity=1, refill_rate=0.5)
        limiter = TokenBucketLimiter(CONFIG, {"slow": override})
        self.assertEqual(limiter.config_for("slow"), override)
        self.assertEqual(limiter.config_for("other"), CONFIG)
        limiter.try_acquire("slow", 0)
        self.assertEqual(limiter.wait_time("slow", 0), 2.0)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ("c", "a", "b"):
            limiter.try_acquire(key, 1)
        self.assertEqual(
            limiter.snapshot(),
            [(key, BucketState(tokens=4, updated_at=1)) for key in ("a", "b", "c")],
        )

    def test_rejects_time_going_backwards_per_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        limiter.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 9)
        self.assertTrue(limiter.try_acquire("b", 9).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        with self.assertRaises(ValueError):
            limiter.try_acquire("", 0)
        with self.assertRaises(TypeError):
            limiter.try_acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", -1)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=6)

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(CONFIG, {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {" ": CONFIG})


class TestEvaluateRequests(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_requests([], CONFIG), [])

    def test_processes_in_time_order_with_stable_ties(self) -> None:
        records = [
            {"key": "a", "at": 2, "cost": 1},
            {"key": "b", "at": 0, "cost": 5},
            {"key": "b", "at": 0},
            {"key": "a", "at": 0, "cost": 5},
        ]
        decisions = evaluate_requests(records, CONFIG)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("b", 0.0, True), ("b", 0.0, False), ("a", 0.0, True), ("a", 2.0, True)],
        )
        self.assertEqual(decisions[1].wait_seconds, 0.5)
        self.assertEqual(decisions[3].tokens_remaining, 3.0)

    def test_uses_overrides(self) -> None:
        records = [{"key": "vip", "at": 0, "cost": 8}]
        decisions = evaluate_requests(
            records, CONFIG, {"vip": BucketConfig(capacity=10, refill_rate=1)}
        )
        self.assertTrue(decisions[0].allowed)
        self.assertEqual(decisions[0].tokens_remaining, 2.0)

    def test_malformed_records(self) -> None:
        cases = [
            ("not a mapping", TypeError),
            ({"at": 0}, ValueError),
            ({"key": "a"}, ValueError),
            ({"key": "", "at": 0}, ValueError),
            ({"key": 3, "at": 0}, TypeError),
            ({"key": "a", "at": "0"}, TypeError),
            ({"key": "a", "at": -1}, ValueError),
            ({"key": "a", "at": 0, "cost": 0}, ValueError),
            ({"key": "a", "at": 0, "cost": 6}, ValueError),
        ]
        for record, error in cases:
            with self.subTest(record=record):
                with self.assertRaisesRegex(error, r"record 1"):
                    evaluate_requests([{"key": "ok", "at": 0}, record], CONFIG)


if __name__ == "__main__":
    unittest.main()
