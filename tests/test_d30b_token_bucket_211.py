import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_token_bucket_211 import (
    BucketConfig,
    BucketState,
    Decision,
    TokenBucketLimiter,
    refill_tokens,
    replay,
    wait_seconds,
)

BAD_NUMBERS = (True, None, "1", float("nan"), float("inf"), 10**400, -1, -0.5)


class TestBucketConfig(unittest.TestCase):
    def test_coerces_to_float(self) -> None:
        config = BucketConfig(capacity=4, refill_rate=2)
        self.assertEqual(config, BucketConfig(4.0, 2.0))
        self.assertIsInstance(config.capacity, float)

    def test_rejects_invalid_values(self) -> None:
        for bad in (*BAD_NUMBERS, 0, 0.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=bad, refill_rate=1)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    BucketConfig(capacity=1, refill_rate=bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            BucketConfig(1, 1).capacity = 2  # type: ignore[misc]


class TestRefillTokens(unittest.TestCase):
    def test_refills_linearly_and_caps_at_capacity(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=2)
        self.assertEqual(refill_tokens(0, 0, config), 0.0)
        self.assertEqual(refill_tokens(1, 2.5, config), 6.0)
        self.assertEqual(refill_tokens(6, 2, config), 10.0)
        self.assertEqual(refill_tokens(10, 100, config), 10.0)

    def test_rejects_invalid_inputs(self) -> None:
        config = BucketConfig(capacity=10, refill_rate=2)
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    refill_tokens(bad, 1, config)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    refill_tokens(1, bad, config)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill_tokens(10.5, 0, config)


class TestWaitSeconds(unittest.TestCase):
    def test_wait_estimates(self) -> None:
        config = BucketConfig(capacity=4, refill_rate=2)
        self.assertEqual(wait_seconds(4, 4, config), 0.0)
        self.assertEqual(wait_seconds(1, 1, config), 0.0)
        self.assertEqual(wait_seconds(0, 1, config), 0.5)
        self.assertEqual(wait_seconds(1, 4, config), 1.5)

    def test_cost_above_burst_ceiling_raises(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(4, 4.5, BucketConfig(capacity=4, refill_rate=2))

    def test_rejects_invalid_inputs(self) -> None:
        config = BucketConfig(capacity=4, refill_rate=2)
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wait_seconds(bad, 1, config)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    wait_seconds(1, bad, config)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wait_seconds(1, 0, config)
        with self.assertRaises(ValueError):
            wait_seconds(5, 1, config)


class TestTokenBucketLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))

    def test_new_key_starts_full_and_drains_to_burst_ceiling(self) -> None:
        results = [self.limiter.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual([d.tokens for d in results], [2.0, 1.0, 0.0, 0.0])
        self.assertEqual(results[-1], Decision("a", 0.0, 1.0, False, 0.0, 1.0))

    def test_refills_between_calls(self) -> None:
        self.assertTrue(self.limiter.try_acquire("a", 0, cost=3).allowed)
        self.assertFalse(self.limiter.try_acquire("a", 1.5, cost=2).allowed)
        self.assertEqual(self.limiter.wait_time("a", 1.5, cost=2), 0.5)
        decision = self.limiter.try_acquire("a", 2, cost=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.tokens, 0.0)
        self.assertEqual(decision.wait_seconds, 0.0)

    def test_refill_never_exceeds_capacity(self) -> None:
        self.limiter.try_acquire("a", 0)
        self.assertEqual(self.limiter.peek("a", 1000), BucketState("a", 3.0, 1000.0))

    def test_denied_attempt_does_not_spend(self) -> None:
        self.limiter.try_acquire("a", 0, cost=2.5)
        denied = self.limiter.try_acquire("a", 0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens, 0.5)
        self.assertEqual(denied.wait_seconds, 0.5)

    def test_keys_are_independent(self) -> None:
        self.limiter.try_acquire("a", 0, cost=3)
        self.assertTrue(self.limiter.try_acquire("b", 0, cost=3).allowed)
        self.assertEqual(self.limiter.wait_time("a", 0), 1.0)
        self.assertEqual(self.limiter.wait_time("c", 0), 0.0)

    def test_overrides(self) -> None:
        limiter = TokenBucketLimiter(
            BucketConfig(capacity=1, refill_rate=1),
            overrides={"vip": BucketConfig(capacity=10, refill_rate=5)},
        )
        self.assertEqual(limiter.config_for("vip"), BucketConfig(10, 5))
        self.assertEqual(limiter.config_for("other"), BucketConfig(1, 1))
        self.assertTrue(limiter.try_acquire("vip", 0, cost=10).allowed)
        with self.assertRaises(ValueError):
            limiter.try_acquire("other", 0, cost=2)

    def test_peek_and_wait_time_do_not_record(self) -> None:
        self.limiter.peek("a", 5)
        self.limiter.wait_time("b", 5)
        self.assertEqual(self.limiter.snapshot(), [])

    def test_snapshot_sorted_by_key(self) -> None:
        for key in ("zeta", "alpha", "mid"):
            self.limiter.try_acquire(key, 1)
        self.assertEqual(
            self.limiter.snapshot(),
            [
                BucketState("alpha", 2.0, 1.0),
                BucketState("mid", 2.0, 1.0),
                BucketState("zeta", 2.0, 1.0),
            ],
        )

    def test_time_going_backwards_raises(self) -> None:
        self.limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 4.999)
        with self.assertRaises(ValueError):
            self.limiter.peek("a", 0)
        self.assertTrue(self.limiter.try_acquire("b", 0).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        for bad_key in ("", "   ", " a", "a\n", 3, None):
            with self.subTest(key=bad_key), self.assertRaises(ValueError):
                self.limiter.try_acquire(bad_key, 0)  # type: ignore[arg-type]
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("a", bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    self.limiter.try_acquire("a", 0, cost=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 0, cost=0)
        with self.assertRaises(ValueError):
            self.limiter.try_acquire("a", 0, cost=3.5)
        self.assertEqual(self.limiter.snapshot(), [])

    def test_rejects_invalid_configs(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"capacity": 1, "refill_rate": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketConfig(1, 1), overrides={"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketConfig(1, 1), overrides={" a": BucketConfig(1, 1)})

    def test_overrides_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketConfig(1, 1), {})  # type: ignore[misc]


class TestReplay(unittest.TestCase):
    CONFIG = BucketConfig(capacity=2, refill_rate=1)

    def test_empty_input(self) -> None:
        self.assertEqual(replay(self.CONFIG, []), [])

    def test_chronological_order_with_stable_ties(self) -> None:
        records = [
            {"key": "a", "at": 1},
            {"key": "b", "at": 0, "cost": 2},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
        ]
        decisions = replay(self.CONFIG, records)
        self.assertEqual(
            [(d.key, d.at, d.allowed) for d in decisions],
            [("b", 0.0, True), ("a", 0.0, True), ("a", 0.0, True), ("a", 0.0, False), ("a", 1.0, True)],
        )
        self.assertEqual(decisions[3].wait_seconds, 1.0)

    def test_deterministic_and_accepts_generators(self) -> None:
        records = [{"key": k, "at": t} for k, t in (("x", 0), ("y", 0.5), ("x", 0.25))]
        first = replay(self.CONFIG, records)
        self.assertEqual(first, replay(self.CONFIG, (r for r in records)))
        self.assertEqual(first, replay(self.CONFIG, records))

    def test_overrides(self) -> None:
        decisions = replay(
            self.CONFIG,
            [{"key": "big", "at": 0, "cost": 5}],
            overrides={"big": BucketConfig(capacity=5, refill_rate=1)},
        )
        self.assertTrue(decisions[0].allowed)

    def test_malformed_records_raise(self) -> None:
        for record in (
            None,
            ["a", 0],
            {"at": 0},
            {"key": "a"},
            {"key": "", "at": 0},
            {"key": "a", "at": -1},
            {"key": "a", "at": "0"},
            {"key": "a", "at": True},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": float("nan")},
            {"key": "a", "at": 0, "extra": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                replay(self.CONFIG, [{"key": "ok", "at": 0}, record])  # type: ignore[list-item]

    def test_cost_above_capacity_raises(self) -> None:
        with self.assertRaises(ValueError):
            replay(self.CONFIG, [{"key": "a", "at": 0, "cost": 3}])


if __name__ == "__main__":
    unittest.main()
