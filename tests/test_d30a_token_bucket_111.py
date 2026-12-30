import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_token_bucket_111 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill_tokens,
    simulate,
    wait_seconds,
)

CONFIG = BucketConfig(capacity=5, refill_rate=2)
BAD_NUMBERS = (True, None, "1", math.nan, math.inf, -math.inf, 10**400, [1])


class TestBucketConfig(unittest.TestCase):
    def test_normalises_to_float(self) -> None:
        config = BucketConfig(capacity=3, refill_rate=0.5)
        self.assertEqual(config, BucketConfig(3.0, 0.5))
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
            CONFIG.capacity = 9  # type: ignore[misc]


class TestRefillTokens(unittest.TestCase):
    def test_refill_math(self) -> None:
        self.assertEqual(refill_tokens(0, 1.5, CONFIG), 3.0)
        self.assertEqual(refill_tokens(1, 0, CONFIG), 1.0)

    def test_caps_at_burst_ceiling(self) -> None:
        self.assertEqual(refill_tokens(4, 10, CONFIG), 5.0)
        self.assertEqual(refill_tokens(5, 0, CONFIG), 5.0)

    def test_rejects_invalid_values(self) -> None:
        for bad in (*BAD_NUMBERS, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    refill_tokens(bad, 1, CONFIG)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    refill_tokens(1, bad, CONFIG)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill_tokens(5.5, 0, CONFIG)


class TestWaitSeconds(unittest.TestCase):
    def test_zero_when_affordable(self) -> None:
        self.assertEqual(wait_seconds(5, 5, CONFIG), 0.0)
        self.assertEqual(wait_seconds(1, 1, CONFIG), 0.0)

    def test_estimates_shortfall(self) -> None:
        self.assertEqual(wait_seconds(0, 1, CONFIG), 0.5)
        self.assertEqual(wait_seconds(1, 5, CONFIG), 2.0)

    def test_rejects_invalid_cost(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -1, 5.01):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(1, bad, CONFIG)  # type: ignore[arg-type]

    def test_rejects_invalid_tokens(self) -> None:
        for bad in (*BAD_NUMBERS, -1, 6):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wait_seconds(bad, 1, CONFIG)  # type: ignore[arg-type]


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(CONFIG)

    def test_new_key_starts_full_and_allows_burst(self) -> None:
        decisions = [self.limiter.acquire("a", 0) for _ in range(6)]
        self.assertEqual([d.allowed for d in decisions], [True] * 5 + [False])
        self.assertEqual(
            decisions[-1],
            Decision(key="a", at=0.0, cost=1.0, allowed=False, tokens_remaining=0.0, wait_seconds=0.5),
        )

    def test_refills_over_time(self) -> None:
        self.limiter.acquire("a", 0, cost=5)
        self.assertEqual(self.limiter.peek("a", 1), 2.0)
        self.assertEqual(self.limiter.wait_time("a", 1, cost=3), 0.5)
        decision = self.limiter.acquire("a", 1.5, cost=3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tokens_remaining, 0.0)
        self.assertEqual(self.limiter.peek("a", 100), 5.0)

    def test_denied_request_consumes_nothing(self) -> None:
        self.limiter.acquire("a", 0, cost=4)
        denied = self.limiter.acquire("a", 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 1.0)
        self.assertEqual(denied.wait_seconds, 0.5)
        self.assertTrue(self.limiter.acquire("a", 0.5, cost=2).allowed)

    def test_keys_are_independent(self) -> None:
        self.limiter.acquire("a", 0, cost=5)
        self.assertTrue(self.limiter.acquire("b", 0, cost=5).allowed)
        self.assertFalse(self.limiter.acquire("a", 0).allowed)

    def test_peek_and_wait_time_do_not_mutate(self) -> None:
        self.assertEqual(self.limiter.peek("a", 0), 5.0)
        self.assertEqual(self.limiter.wait_time("a", 0, cost=5), 0.0)
        self.assertEqual(self.limiter.snapshot(), ())

    def test_snapshot_sorted_by_key(self) -> None:
        self.limiter.acquire("zeta", 1)
        self.limiter.acquire("alpha", 2, cost=2)
        self.assertEqual(
            self.limiter.snapshot(),
            (BucketState("alpha", 3.0, 2.0), BucketState("zeta", 4.0, 1.0)),
        )

    def test_time_cannot_run_backwards(self) -> None:
        self.limiter.acquire("a", 10)
        for call in (
            lambda: self.limiter.acquire("a", 9),
            lambda: self.limiter.peek("a", 9.99),
            lambda: self.limiter.wait_time("a", 0),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertTrue(self.limiter.acquire("b", 0).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        for bad_key in ("", "   ", None, 3):
            with self.subTest(key=bad_key), self.assertRaises(ValueError):
                self.limiter.acquire(bad_key, 0)  # type: ignore[arg-type]
        for bad in (*BAD_NUMBERS, -1):
            with self.subTest(now=bad), self.assertRaises(ValueError):
                self.limiter.acquire("a", bad)  # type: ignore[arg-type]
        for bad in (*BAD_NUMBERS, 0, -1, 6):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                self.limiter.acquire("a", 0, cost=bad)  # type: ignore[arg-type]
        self.assertEqual(self.limiter.snapshot(), ())

    def test_rejects_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]

    def test_decision_is_frozen(self) -> None:
        decision = self.limiter.acquire("a", 0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate(CONFIG, []), [])

    def test_processes_chronologically_with_stable_ties(self) -> None:
        requests = [
            {"key": "a", "at": 1, "cost": 5},
            {"key": "b", "at": 0},
            {"key": "a", "at": 0, "cost": 5},
            {"key": "a", "at": 1},
        ]
        decisions = simulate(CONFIG, requests)
        self.assertEqual(
            [(d.key, d.at, d.cost, d.allowed) for d in decisions],
            [("b", 0.0, 1.0, True), ("a", 0.0, 5.0, True), ("a", 1.0, 5.0, False), ("a", 1.0, 1.0, True)],
        )
        self.assertEqual(decisions[2].wait_seconds, 1.5)
        self.assertEqual(decisions[3].tokens_remaining, 1.0)

    def test_deterministic_and_accepts_generators(self) -> None:
        requests = [{"key": k, "at": t} for k, t in (("x", 2), ("y", 1), ("x", 0))]
        first = simulate(CONFIG, requests)
        second = simulate(CONFIG, (r for r in requests))
        self.assertEqual(first, second)

    def test_boundary_cost_equal_to_capacity(self) -> None:
        (decision,) = simulate(CONFIG, [{"key": "a", "at": 0, "cost": 5}])
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tokens_remaining, 0.0)

    def test_rejects_malformed_records(self) -> None:
        for record in (
            "a",
            None,
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": "a", "at": -1},
            {"key": "a", "at": "0"},
            {"key": "a", "at": True},
            {"key": "a", "at": math.nan},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": 6},
            {"key": "a", "at": 0, "cost": None},
            {"key": "a", "at": 0, "extra": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                simulate(CONFIG, [{"key": "ok", "at": 0}, record])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
