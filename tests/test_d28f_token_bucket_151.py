import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_token_bucket_151 import (
    BucketConfig,
    BucketState,
    Request,
    TokenBucketError,
    TokenBucketLimiter,
    refill_tokens,
)

BAD_NUMBERS = (None, "1", True, math.nan, math.inf, -math.inf, 10**400)


class TestRefill(unittest.TestCase):
    def test_refills_and_caps_at_capacity(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(refill_tokens(config, 0, 0), 0.0)
        self.assertEqual(refill_tokens(config, 1, 1.5), 4.0)
        self.assertEqual(refill_tokens(config, 1, 100), 5.0)

    def test_invalid_arguments_raise(self) -> None:
        config = BucketConfig(capacity=5, refill_rate=2)
        for tokens, elapsed in ((-0.001, 0), (5.001, 0), (0, -0.001), ("1", 0)):
            with self.subTest(tokens=tokens, elapsed=elapsed), self.assertRaises(TokenBucketError):
                refill_tokens(config, tokens, elapsed)
        with self.assertRaises(TokenBucketError):
            refill_tokens(None, 0, 0)  # type: ignore[arg-type]


class TestLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=2, refill_rate=1))

    def test_burst_then_denied_then_refilled(self) -> None:
        self.assertEqual(self.limiter.acquire("a", at=0).remaining, 1.0)
        self.assertTrue(self.limiter.acquire("a", at=0).allowed)
        denied = self.limiter.acquire("a", at=0.25)
        self.assertFalse(denied.allowed)
        self.assertEqual((denied.remaining, denied.retry_after), (0.25, 0.75))
        self.assertTrue(self.limiter.acquire("a", at=1).allowed)

    def test_keys_are_independent(self) -> None:
        self.limiter.acquire("a", at=0, cost=2)
        self.assertTrue(self.limiter.acquire("b", at=0, cost=2).allowed)

    def test_overrides(self) -> None:
        limiter = TokenBucketLimiter(overrides={"vip": BucketConfig(10, 1)})
        self.assertTrue(limiter.acquire("vip", at=0, cost=10).allowed)
        with self.assertRaises(TokenBucketError):
            limiter.acquire("other", at=0)

    def test_cost_above_capacity_never_fits(self) -> None:
        decision = self.limiter.acquire("a", at=0, cost=2.001)
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.retry_after)
        self.assertIsNone(self.limiter.wait_time("a", at=0, cost=3))
        self.assertEqual(decision.remaining, 2.0)

    def test_decimal_refills_are_exact(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=1))
        limiter.acquire("a", at=0)
        for step in range(1, 10):
            self.assertFalse(limiter.acquire("a", at=step / 10).allowed)
        self.assertTrue(limiter.acquire("a", at=1.0).allowed)

    def test_wait_is_rounded_up_and_sufficient(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=3))
        limiter.acquire("a", at=0)
        wait = limiter.wait_time("a", at=0)
        self.assertAlmostEqual(wait, 1 / 3)
        self.assertTrue(limiter.acquire("a", at=wait).allowed)

    def test_queries_do_not_change_state(self) -> None:
        self.limiter.acquire("a", at=0, cost=2)
        self.assertEqual(self.limiter.available("a", at=10), 2.0)
        self.assertEqual(self.limiter.wait_time("a", at=0.5), 0.5)
        self.assertEqual(self.limiter.available("new", at=0), 2.0)
        self.assertEqual(self.limiter.snapshot(), [BucketState("a", 0.0, 0.0)])

    def test_time_backwards_raises(self) -> None:
        self.limiter.acquire("a", at=5)
        with self.assertRaises(TokenBucketError):
            self.limiter.acquire("a", at=4.999)
        self.assertTrue(self.limiter.acquire("b", at=0).allowed)


class TestProcess(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=1, refill_rate=1))

    def test_orders_by_time_then_key_then_input(self) -> None:
        records = [
            {"key": "b", "at": 1},
            {"key": "b", "at": 0, "cost": 1},
            Request("a", at=1, cost=0.5),
            {"key": "a", "at": 1, "cost": 1},
        ]
        decisions = self.limiter.process(records)
        self.assertEqual(
            [(d.at, d.key, d.cost, d.allowed) for d in decisions],
            [(0, "b", 1, True), (1, "a", 0.5, True), (1, "a", 1, False), (1, "b", 1, True)],
        )
        self.assertEqual([s.key for s in self.limiter.snapshot()], ["a", "b"])

    def test_empty_batch(self) -> None:
        self.assertEqual(self.limiter.process([]), [])
        self.assertEqual(self.limiter.snapshot(), [])

    def test_malformed_records_leave_state_unchanged(self) -> None:
        bad_records = (
            None,
            {},
            {"key": "a"},
            {"at": 0},
            {"key": "a", "at": 0, "extra": 1},
            {"key": "a", "at": 0, 1: 1},
            {"key": "", "at": 0},
            {"key": "  ", "at": 0},
            {"key": 1, "at": 0},
            {"key": "a", "at": -0.001},
            {"key": "a", "at": 0, "cost": 0},
            {"key": "a", "at": 0, "cost": None},
        )
        for bad in bad_records:
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                self.limiter.process([{"key": "ok", "at": 0}, bad])
            self.assertEqual(self.limiter.snapshot(), [])

    def test_stale_record_leaves_state_unchanged(self) -> None:
        self.limiter.acquire("z", at=5)
        with self.assertRaises(TokenBucketError):
            self.limiter.process([{"key": "a", "at": 0}, {"key": "z", "at": 4}])
        self.assertEqual([s.key for s in self.limiter.snapshot()], ["z"])

    def test_non_iterable_batches_raise(self) -> None:
        for bad in (None, 1, "", {}):
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                self.limiter.process(bad)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_bad_config_numbers(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -0.001):
            with self.subTest(bad=bad):
                with self.assertRaises(TokenBucketError):
                    BucketConfig(capacity=bad, refill_rate=1)
                with self.assertRaises(TokenBucketError):
                    BucketConfig(capacity=1, refill_rate=bad)
        with self.assertRaises(TokenBucketError):
            BucketConfig(capacity=1e308, refill_rate=1e-308)

    def test_bad_call_arguments(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1))
        for bad in (*BAD_NUMBERS, -0.001):
            for method in (limiter.acquire, limiter.wait_time):
                with self.subTest(bad=bad, method=method.__name__):
                    with self.assertRaises(TokenBucketError):
                        method("a", at=bad)
                    with self.assertRaises(TokenBucketError):
                        method("a", at=0, cost=bad)
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                limiter.available("a", at=bad)

    def test_bad_limiter_arguments(self) -> None:
        config = BucketConfig(1, 1)
        for kwargs in (
            {"default": 1},
            {"overrides": []},
            {"overrides": {"": config}},
            {"overrides": {"a": None}},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TokenBucketError):
                TokenBucketLimiter(**kwargs)

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            BucketConfig(1, 1).capacity = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
