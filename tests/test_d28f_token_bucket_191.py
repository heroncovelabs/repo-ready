import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_191 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    evaluate_requests,
    refill,
    wait_time,
)

CONFIG = BucketConfig(capacity=3, refill_rate=1)


class TestBucketConfig(unittest.TestCase):
    def test_accepts_positive_numbers(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=0.5)
        self.assertEqual((config.capacity, config.refill_rate), (10, 0.5))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CONFIG.capacity = 5  # type: ignore[misc]

    def test_rejects_non_positive_values(self) -> None:
        for capacity, rate in [(0, 1), (-1, 1), (1, 0), (1, -0.5)]:
            with self.subTest(capacity=capacity, rate=rate):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=capacity, refill_rate=rate)

    def test_rejects_non_finite_values(self) -> None:
        for value in [float("inf"), float("nan")]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=value, refill_rate=1)
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=value)

    def test_rejects_non_numbers(self) -> None:
        for value in ["3", None, True]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    BucketConfig(capacity=value, refill_rate=1)  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.1, updated_at=0)

    def test_rejects_bad_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=1, updated_at="now")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=float("nan"))


class TestRefill(unittest.TestCase):
    def test_adds_tokens_for_elapsed_time(self) -> None:
        state = refill(BucketState(tokens=0.5, updated_at=10), CONFIG, 11.5)
        self.assertEqual(state, BucketState(tokens=2.0, updated_at=11.5))

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill(BucketState(tokens=2, updated_at=0), CONFIG, 100)
        self.assertEqual(state.tokens, 3.0)

    def test_zero_elapsed_is_unchanged(self) -> None:
        state = refill(BucketState(tokens=1, updated_at=5), CONFIG, 5)
        self.assertEqual(state, BucketState(tokens=1.0, updated_at=5.0))

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1, updated_at=5), CONFIG, 4.9)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_tokens_available(self) -> None:
        self.assertEqual(wait_time(BucketState(tokens=3, updated_at=0), CONFIG, 3, 0), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=2)
        state = BucketState(tokens=1, updated_at=0)
        self.assertEqual(wait_time(state, config, 6, 0), 2.5)
        self.assertEqual(wait_time(state, config, 6, 1), 1.5)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(tokens=0, updated_at=0)
        for cost in [0, -1, 3.5]:
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    wait_time(state, CONFIG, cost, 0)
        with self.assertRaises(TypeError):
            wait_time(state, CONFIG, "1", 0)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def test_burst_then_deny_then_refill(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        allowed = [limiter.acquire("a", 0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])
        denied = limiter.acquire("a", 0.25)
        self.assertEqual(
            denied,
            Decision(
                key="a", at=0.25, cost=1.0, allowed=False, tokens_remaining=0.25, retry_after=0.75
            ),
        )
        self.assertTrue(limiter.acquire("a", 1.0).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertTrue(limiter.acquire("a", 0, cost=3).allowed)
        self.assertFalse(limiter.acquire("a", 0).allowed)
        self.assertTrue(limiter.acquire("b", 0, cost=3).allowed)

    def test_overrides_apply_per_key(self) -> None:
        fast = BucketConfig(capacity=10, refill_rate=5)
        limiter = TokenBucketLimiter(CONFIG, {"vip": fast})
        self.assertIs(limiter.config_for("vip"), fast)
        self.assertIs(limiter.config_for("other"), CONFIG)
        self.assertTrue(limiter.acquire("vip", 0, cost=10).allowed)
        self.assertEqual(limiter.estimate_wait("vip", 0, cost=5), 1.0)

    def test_peek_and_estimate_do_not_consume(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        self.assertEqual(limiter.peek("a", 0), 3.0)
        self.assertEqual(limiter.estimate_wait("a", 0, cost=3), 0.0)
        self.assertEqual(limiter.snapshot(0), [])
        limiter.acquire("a", 0, cost=2)
        self.assertEqual(limiter.estimate_wait("a", 0, cost=3), 2.0)
        self.assertEqual(limiter.peek("a", 0.5), 1.5)

    def test_snapshot_is_sorted_by_key(self) -> None:
        limiter = TokenBucketLimiter(CONFIG)
        for key in ["zeta", "alpha", "mid"]:
            limiter.acquire(key, 0, cost=2)
        self.assertEqual(limiter.snapshot(1), [("alpha", 2.0), ("mid", 2.0), ("zeta", 2.0)])

    def test_fractional_cost_boundary(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=0.5))
        self.assertTrue(limiter.acquire("a", 0, cost=1).allowed)
        self.assertFalse(limiter.acquire("a", 1.999, cost=1).allowed)
        self.assertTrue(limiter.acquire("a", 2.0, cost=1).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(CONFIG, {"a": "fast"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(CONFIG, {" ": CONFIG})
        limiter = TokenBucketLimiter(CONFIG)
        with self.assertRaises(ValueError):
            limiter.acquire("", 0)
        with self.assertRaises(TypeError):
            limiter.acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.acquire("a", 0, cost=4)
        limiter.acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 4)


class TestEvaluateRequests(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_requests([], CONFIG), [])

    def test_orders_by_time_then_input_order(self) -> None:
        records = [
            {"key": "a", "at": 2},
            {"key": "b", "at": 0, "cost": 3},
            {"key": "a", "at": 0, "cost": 3},
            {"key": "b", "at": 0},
        ]
        decisions = evaluate_requests(records, CONFIG)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("b", 0.0, True), ("a", 0.0, True), ("b", 0.0, False), ("a", 2.0, True)],
        )
        self.assertEqual(decisions[2].retry_after, 1.0)
        self.assertEqual(evaluate_requests(records, CONFIG), decisions)

    def test_uses_overrides(self) -> None:
        records = [{"key": "vip", "at": 0, "cost": 5}]
        decisions = evaluate_requests(
            records, CONFIG, {"vip": BucketConfig(capacity=5, refill_rate=1)}
        )
        self.assertTrue(decisions[0].allowed)

    def test_rejects_malformed_records(self) -> None:
        bad_records = [
            ["key", "a"],
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": 7, "at": 0},
            {"key": "a", "at": "soon"},
            {"key": "a", "at": float("nan")},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": 4},
            {"key": "a", "at": 0, "cost": True},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "record 1"):
                    evaluate_requests([{"key": "ok", "at": 0}, record], CONFIG)


if __name__ == "__main__":
    unittest.main()
