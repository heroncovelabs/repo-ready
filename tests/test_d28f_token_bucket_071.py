import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d28f_token_bucket_071 import (
    AcquireResult,
    MultiKeyTokenBucket,
    TokenBucketConfig,
    refill_tokens,
    wait_time_ms_for,
)


def make(capacity: int = 3, amount: int = 1, period: int = 1000) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(TokenBucketConfig(capacity, amount, period))


class TestConfig(unittest.TestCase):
    def test_valid_config_is_frozen(self) -> None:
        cfg = TokenBucketConfig(5, 2, 1000)
        self.assertEqual((cfg.capacity, cfg.refill_amount, cfg.refill_period_ms), (5, 2, 1000))
        with self.assertRaises(FrozenInstanceError):
            cfg.capacity = 9  # type: ignore[misc]

    def test_boundary_minimums_accepted(self) -> None:
        TokenBucketConfig(1, 1, 1)

    def test_rejects_zero_or_negative(self) -> None:
        for args in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 1, 1), (1, -1, 1), (1, 1, -5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TokenBucketConfig(*args)

    def test_rejects_bool_float_str_none(self) -> None:
        for bad in (True, 1.0, "1", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketConfig(bad, 1, 1)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketConfig(1, bad, 1)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketConfig(1, 1, bad)  # type: ignore[arg-type]

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        cfg = TokenBucketConfig(10**400, 1, 1)
        self.assertEqual(cfg.capacity, 10**400)

    def test_manager_requires_config_instance(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_drains(self) -> None:
        bucket = make(capacity=3)
        results = [bucket.acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.tokens_after for r in results], [2, 1, 0, 0])
        self.assertIsInstance(results[0], AcquireResult)
        self.assertEqual(results[0].key, "a")
        self.assertEqual(results[0].cost, 1)
        self.assertEqual(results[0].wait_ms, 0)

    def test_denied_reports_wait_until_enough_tokens(self) -> None:
        bucket = make(capacity=1, amount=1, period=1000)
        bucket.acquire("a", 0)
        denied = bucket.acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_ms, 1000)

    def test_multi_cost(self) -> None:
        bucket = make(capacity=5, amount=1, period=1000)
        self.assertTrue(bucket.acquire("a", 0, cost=5).allowed)
        r = bucket.acquire("a", 0, cost=2)
        self.assertFalse(r.allowed)
        self.assertEqual(r.wait_ms, 2000)
        self.assertEqual(r.cost, 2)

    def test_denied_does_not_spend_tokens(self) -> None:
        bucket = make(capacity=2, amount=1, period=1000)
        bucket.acquire("a", 0, cost=2)
        self.assertFalse(bucket.acquire("a", 500, cost=2).allowed)
        self.assertEqual(bucket.available("a", 500), Fraction(1, 2))

    def test_keys_are_independent(self) -> None:
        bucket = make(capacity=1)
        self.assertTrue(bucket.acquire("a", 0).allowed)
        self.assertFalse(bucket.acquire("a", 0).allowed)
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_rejects_invalid_key(self) -> None:
        bucket = make()
        with self.assertRaises(ValueError):
            bucket.acquire("", 0)
        for bad in (None, 1, b"a", ("a",), ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                bucket.acquire(bad, 0)  # type: ignore[arg-type]

    def test_rejects_invalid_now(self) -> None:
        bucket = make()
        for bad in (-1, 1.5, "0", None, True):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                bucket.acquire("a", bad)  # type: ignore[arg-type]

    def test_rejects_invalid_cost(self) -> None:
        bucket = make(capacity=3)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=0)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=4)
        for bad in (1.0, "1", None, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                bucket.acquire("a", 0, cost=bad)  # type: ignore[arg-type]

    def test_failed_validation_does_not_create_key(self) -> None:
        bucket = make(capacity=3)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=9)
        self.assertEqual(bucket.keys(), ())


class TestRefill(unittest.TestCase):
    def test_partial_refill_is_exact(self) -> None:
        bucket = make(capacity=3, amount=1, period=1000)
        bucket.acquire("a", 0, cost=3)
        self.assertEqual(bucket.available("a", 250), Fraction(1, 4))
        self.assertFalse(bucket.acquire("a", 250).allowed)
        self.assertEqual(bucket.available("a", 1000), Fraction(1))
        self.assertTrue(bucket.acquire("a", 1000).allowed)

    def test_refill_caps_at_burst_ceiling(self) -> None:
        bucket = make(capacity=3, amount=1, period=1000)
        bucket.acquire("a", 0)
        self.assertEqual(bucket.available("a", 10**9), Fraction(3))

    def test_refill_amount_greater_than_one(self) -> None:
        bucket = make(capacity=10, amount=4, period=1000)
        bucket.acquire("a", 0, cost=10)
        self.assertEqual(bucket.available("a", 500), Fraction(2))

    def test_no_refill_at_same_instant(self) -> None:
        bucket = make(capacity=1)
        bucket.acquire("a", 7)
        self.assertEqual(bucket.available("a", 7), Fraction(0))

    def test_clock_going_backwards_is_rejected(self) -> None:
        bucket = make()
        bucket.acquire("a", 100)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 99)
        with self.assertRaises(ValueError):
            bucket.available("a", 99)
        # Other keys are unaffected by this key's clock.
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_refill_tokens_function(self) -> None:
        cfg = TokenBucketConfig(4, 1, 1000)
        self.assertEqual(refill_tokens(Fraction(0), 2000, cfg), Fraction(2))
        self.assertEqual(refill_tokens(Fraction(3), 5000, cfg), Fraction(4))
        self.assertEqual(refill_tokens(Fraction(0), 0, cfg), Fraction(0))

    def test_refill_tokens_validates_arguments(self) -> None:
        cfg = TokenBucketConfig(4, 1, 1000)
        with self.assertRaises(TypeError):
            refill_tokens(0, 0, cfg)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill_tokens(Fraction(0), -1, cfg)
        with self.assertRaises(TypeError):
            refill_tokens(Fraction(0), 0, {})  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        bucket = make(capacity=2)
        self.assertEqual(bucket.wait_time_ms("a", 0, cost=2), 0)

    def test_wait_is_ceiling_of_missing_time(self) -> None:
        bucket = make(capacity=3, amount=2, period=1000)
        bucket.acquire("a", 0, cost=3)
        # need 1 token at 2 tokens/second -> 500 ms
        self.assertEqual(bucket.wait_time_ms("a", 0), 500)
        # need 3 tokens -> 1500 ms
        self.assertEqual(bucket.wait_time_ms("a", 0, cost=3), 1500)
        # after 250 ms, 0.5 token is present; need 0.5 more -> 250 ms
        self.assertEqual(bucket.wait_time_ms("a", 250), 250)

    def test_wait_rounds_up_to_whole_ms(self) -> None:
        bucket = make(capacity=1, amount=3, period=1000)
        bucket.acquire("a", 0)
        # 1 token at 3 per second is 333.33.. ms -> 334
        self.assertEqual(bucket.wait_time_ms("a", 0), 334)

    def test_wait_time_is_estimate_only(self) -> None:
        bucket = make(capacity=1)
        bucket.acquire("a", 0)
        bucket.wait_time_ms("a", 500)
        self.assertEqual(bucket.keys(), ("a",))
        self.assertEqual(bucket.snapshot()["a"], (Fraction(0), 0))
        self.assertTrue(bucket.acquire("a", 1000).allowed)

    def test_wait_for_unknown_key_is_zero(self) -> None:
        bucket = make()
        self.assertEqual(bucket.wait_time_ms("new", 0), 0)
        self.assertEqual(bucket.keys(), ())

    def test_wait_is_consistent_with_acquire(self) -> None:
        bucket = make(capacity=2, amount=1, period=700)
        bucket.acquire("a", 0, cost=2)
        wait = bucket.wait_time_ms("a", 0)
        self.assertFalse(bucket.acquire("a", wait - 1).allowed)
        self.assertTrue(bucket.acquire("a", wait).allowed)

    def test_wait_time_ms_for_function(self) -> None:
        cfg = TokenBucketConfig(5, 1, 1000)
        self.assertEqual(wait_time_ms_for(Fraction(5), 5, cfg), 0)
        self.assertEqual(wait_time_ms_for(Fraction(0), 5, cfg), 5000)
        self.assertEqual(wait_time_ms_for(Fraction(1, 3), 1, cfg), 667)

    def test_wait_time_ms_for_validates_arguments(self) -> None:
        cfg = TokenBucketConfig(5, 1, 1000)
        with self.assertRaises(ValueError):
            wait_time_ms_for(Fraction(0), 6, cfg)
        with self.assertRaises(ValueError):
            wait_time_ms_for(Fraction(0), 0, cfg)
        with self.assertRaises(TypeError):
            wait_time_ms_for(0, 1, cfg)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            wait_time_ms_for(Fraction(0), 1.0, cfg)  # type: ignore[arg-type]


class TestKeysAndSnapshot(unittest.TestCase):
    def test_keys_sorted_deterministically(self) -> None:
        bucket = make()
        for k in ("gamma", "alpha", "beta"):
            bucket.acquire(k, 0)
        self.assertEqual(bucket.keys(), ("alpha", "beta", "gamma"))
        self.assertEqual(list(bucket.snapshot()), ["alpha", "beta", "gamma"])

    def test_empty_manager(self) -> None:
        bucket = make()
        self.assertEqual(bucket.keys(), ())
        self.assertEqual(dict(bucket.snapshot()), {})

    def test_same_operations_give_same_state(self) -> None:
        def run() -> list[tuple[bool, int]]:
            b = make(capacity=2, amount=3, period=700)
            out = []
            for t, k in [(0, "x"), (0, "y"), (100, "x"), (250, "x"), (900, "y")]:
                r = b.acquire(k, t)
                out.append((r.allowed, r.wait_ms))
            return out

        self.assertEqual(run(), run())

    def test_snapshot_reports_stored_state(self) -> None:
        bucket = make(capacity=3)
        bucket.acquire("a", 5, cost=2)
        self.assertEqual(bucket.snapshot()["a"], (Fraction(1), 5))


if __name__ == "__main__":
    unittest.main()
