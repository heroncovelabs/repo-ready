import dataclasses
import unittest
from fractions import Fraction

from repo_ready.d30a_token_bucket_131 import (
    AcquireResult,
    BucketPolicy,
    BucketSnapshot,
    MultiKeyTokenBucket,
)


def make(capacity=5, amount=1, period=10, overrides=None) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(
        BucketPolicy(capacity=capacity, refill_amount=amount, refill_period=period),
        overrides=overrides or {},
    )


class TestBucketPolicy(unittest.TestCase):
    def test_valid_policy_is_frozen(self) -> None:
        p = BucketPolicy(capacity=3, refill_amount=2, refill_period=7)
        self.assertEqual((p.capacity, p.refill_amount, p.refill_period), (3, 2, 7))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.capacity = 4  # type: ignore[misc]

    def test_capacity_minimum_is_one(self) -> None:
        self.assertEqual(BucketPolicy(1, 1, 1).capacity, 1)
        with self.assertRaises(ValueError):
            BucketPolicy(0, 1, 1)

    def test_refill_amount_minimum_is_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 0, 1)

    def test_refill_period_minimum_is_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 1, 0)

    def test_negative_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(-1, 1, 1)
        with self.assertRaises(ValueError):
            BucketPolicy(1, -1, 1)
        with self.assertRaises(ValueError):
            BucketPolicy(1, 1, -5)

    def test_bool_rejected_as_int(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(True, 1, 1)  # type: ignore[arg-type]

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1.0, 1, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BucketPolicy(1, 1.5, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BucketPolicy(1, 1, "10")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(None, 1, 1)  # type: ignore[arg-type]

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        big = 10**400
        p = BucketPolicy(big, 1, big)
        self.assertEqual(p.capacity, big)


class TestConstructorValidation(unittest.TestCase):
    def test_default_policy_must_be_bucket_policy(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        p = BucketPolicy(1, 1, 1)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(p, overrides=[("a", p)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(p, overrides=None)  # type: ignore[arg-type]

    def test_override_key_must_be_str(self) -> None:
        p = BucketPolicy(1, 1, 1)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(p, overrides={1: p})  # type: ignore[dict-item]

    def test_override_key_must_be_non_empty(self) -> None:
        p = BucketPolicy(1, 1, 1)
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(p, overrides={"": p})

    def test_override_value_must_be_policy(self) -> None:
        p = BucketPolicy(1, 1, 1)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(p, overrides={"a": (1, 1, 1)})  # type: ignore[dict-item]

    def test_overrides_are_copied_and_sorted(self) -> None:
        p = BucketPolicy(1, 1, 1)
        src = {"z": p, "a": BucketPolicy(2, 1, 1)}
        bucket = MultiKeyTokenBucket(p, overrides=src)
        src["m"] = p
        self.assertEqual(list(bucket.overrides), ["a", "z"])


class TestAcquireHappyPath(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        b = make(capacity=3)
        self.assertEqual(b.available("k", 0), 3)

    def test_acquire_consumes_until_empty(self) -> None:
        b = make(capacity=2, period=100)
        r1 = b.try_acquire("k", 0)
        r2 = b.try_acquire("k", 0)
        r3 = b.try_acquire("k", 0)
        self.assertEqual(r1, AcquireResult("k", True, 1, 0))
        self.assertEqual(r2, AcquireResult("k", True, 0, 0))
        self.assertEqual(r3.allowed, False)
        self.assertEqual(r3.remaining, 0)
        self.assertEqual(r3.retry_after, 100)

    def test_denied_request_does_not_consume(self) -> None:
        b = make(capacity=1, period=10)
        b.try_acquire("k", 0)
        b.try_acquire("k", 0)
        self.assertEqual(b.available("k", 0), 0)
        self.assertEqual(b.try_acquire("k", 9).retry_after, 1)
        self.assertEqual(b.try_acquire("k", 10).allowed, True)

    def test_cost_greater_than_one(self) -> None:
        b = make(capacity=5, period=10)
        r = b.try_acquire("k", 0, cost=3)
        self.assertEqual(r, AcquireResult("k", True, 2, 0))
        r = b.try_acquire("k", 0, cost=3)
        self.assertFalse(r.allowed)
        self.assertEqual(r.retry_after, 10)

    def test_cost_equal_capacity_allowed_when_full(self) -> None:
        b = make(capacity=4)
        self.assertEqual(b.try_acquire("k", 0, cost=4).remaining, 0)


class TestRefillMath(unittest.TestCase):
    def test_refill_per_period(self) -> None:
        b = make(capacity=10, amount=2, period=5)
        for _ in range(10):
            b.try_acquire("k", 0)
        self.assertEqual(b.available("k", 4), 1)  # 1.6 tokens, whole part 1
        self.assertEqual(b.available("k", 5), 2)
        self.assertEqual(b.available("k", 10), 4)

    def test_partial_refill_is_fractional_and_accumulates(self) -> None:
        b = make(capacity=10, amount=1, period=3)
        for _ in range(10):
            b.try_acquire("k", 0)
        # After 2 ticks, 2/3 token: not yet whole.
        self.assertEqual(b.available("k", 2), 0)
        self.assertEqual(b.try_acquire("k", 2).allowed, False)
        # After 3 ticks, exactly one token.
        self.assertEqual(b.available("k", 3), 1)

    def test_refill_is_capped_at_capacity(self) -> None:
        b = make(capacity=3, amount=5, period=1)
        b.try_acquire("k", 0)
        self.assertEqual(b.available("k", 1000), 3)

    def test_fraction_carries_across_calls(self) -> None:
        b = make(capacity=10, amount=1, period=2)
        for _ in range(10):
            b.try_acquire("k", 0)
        self.assertEqual(b.available("k", 1), 0)
        self.assertEqual(b.available("k", 2), 1)
        self.assertEqual(b.available("k", 3), 1)
        self.assertEqual(b.available("k", 4), 2)

    def test_cap_discards_surplus_refill(self) -> None:
        # Refill beyond capacity is lost, not banked.
        b = make(capacity=2, amount=1, period=1)
        b.try_acquire("k", 0, cost=2)
        self.assertEqual(b.available("k", 1000), 2)  # capped, not 1000
        b.try_acquire("k", 1000)  # 1 left
        self.assertEqual(b.available("k", 1001), 2)  # not 3


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        b = make(capacity=2)
        self.assertEqual(b.wait_time("k", 0), 0)
        self.assertEqual(b.wait_time("k", 0, cost=2), 0)

    def test_ceiling_of_fractional_wait(self) -> None:
        b = make(capacity=1, amount=2, period=5)
        b.try_acquire("k", 0)
        # Need 1 token; 2 tokens per 5 ticks -> 2.5 ticks -> ceil 3.
        self.assertEqual(b.wait_time("k", 0), 3)

    def test_wait_time_shrinks_as_time_passes(self) -> None:
        b = make(capacity=1, amount=1, period=10)
        b.try_acquire("k", 0)
        self.assertEqual(b.wait_time("k", 0), 10)
        self.assertEqual(b.wait_time("k", 4), 6)
        self.assertEqual(b.wait_time("k", 10), 0)

    def test_wait_time_does_not_consume(self) -> None:
        b = make(capacity=2, period=10)
        b.wait_time("k", 0, cost=2)
        self.assertEqual(b.available("k", 0), 2)

    def test_wait_time_matches_try_acquire_retry_after(self) -> None:
        b = make(capacity=3, amount=2, period=7)
        for _ in range(3):
            b.try_acquire("k", 0)
        expected = b.wait_time("k", 1, cost=2)
        self.assertEqual(b.try_acquire("k", 1, cost=2).retry_after, expected)

    def test_wait_time_cost_exceeds_capacity(self) -> None:
        b = make(capacity=2)
        with self.assertRaises(ValueError):
            b.wait_time("k", 0, cost=3)


class TestPerKeyIsolation(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        b = make(capacity=1, period=100)
        self.assertTrue(b.try_acquire("a", 0).allowed)
        self.assertFalse(b.try_acquire("a", 0).allowed)
        self.assertTrue(b.try_acquire("b", 0).allowed)

    def test_override_policy_applies_to_key_only(self) -> None:
        b = make(capacity=1, period=100, overrides={"vip": BucketPolicy(3, 1, 100)})
        self.assertEqual(b.available("vip", 0), 3)
        self.assertEqual(b.available("other", 0), 1)
        self.assertEqual(b.policy_for("vip").capacity, 3)
        self.assertEqual(b.policy_for("other").capacity, 1)

    def test_override_refill_rate_used(self) -> None:
        b = make(capacity=1, period=100, overrides={"fast": BucketPolicy(1, 1, 2)})
        b.try_acquire("fast", 0)
        self.assertEqual(b.wait_time("fast", 0), 2)

    def test_unseen_key_is_not_created_by_policy_lookup(self) -> None:
        b = make()
        b.policy_for("x")
        self.assertEqual(b.snapshot(0), ())


class TestSnapshotOrdering(unittest.TestCase):
    def test_snapshot_sorted_by_key(self) -> None:
        b = make(capacity=4)
        for key in ["m", "a", "z", "b"]:
            b.try_acquire(key, 0)
        snap = b.snapshot(0)
        self.assertEqual([s.key for s in snap], ["a", "b", "m", "z"])
        self.assertIsInstance(snap[0], BucketSnapshot)

    def test_snapshot_values(self) -> None:
        b = make(capacity=4, amount=1, period=2)
        b.try_acquire("k", 0, cost=3)
        (s,) = b.snapshot(1)
        self.assertEqual(s.tokens, Fraction(3, 2))
        self.assertEqual(s.available, 1)
        self.assertEqual(s.capacity, 4)
        self.assertEqual(s.updated_at, 1)

    def test_snapshot_empty(self) -> None:
        self.assertEqual(make().snapshot(0), ())

    def test_snapshot_is_deterministic_across_insertion_orders(self) -> None:
        a = make(capacity=2)
        c = make(capacity=2)
        for key in ["x", "y", "w"]:
            a.try_acquire(key, 0)
        for key in ["w", "y", "x"]:
            c.try_acquire(key, 0)
        self.assertEqual(a.snapshot(0), c.snapshot(0))


class TestTimeValidation(unittest.TestCase):
    def test_time_moving_backwards_rejected(self) -> None:
        b = make()
        b.try_acquire("k", 10)
        with self.assertRaises(ValueError):
            b.try_acquire("k", 9)
        with self.assertRaises(ValueError):
            b.available("k", 5)

    def test_backwards_time_is_per_key(self) -> None:
        b = make()
        b.try_acquire("a", 10)
        self.assertEqual(b.available("b", 0), 5)

    def test_same_time_repeated_is_ok(self) -> None:
        b = make(capacity=2)
        b.try_acquire("k", 5)
        self.assertEqual(b.available("k", 5), 1)

    def test_now_must_be_int(self) -> None:
        b = make()
        with self.assertRaises(TypeError):
            b.available("k", 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            b.try_acquire("k", "1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            b.snapshot(None)  # type: ignore[arg-type]

    def test_now_must_be_non_negative(self) -> None:
        b = make()
        with self.assertRaises(ValueError):
            b.available("k", -1)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make().available("k", True)  # type: ignore[arg-type]

    def test_huge_now_is_accepted(self) -> None:
        b = make(capacity=3)
        self.assertEqual(b.available("k", 10**50), 3)


class TestInputValidation(unittest.TestCase):
    def test_key_must_be_str(self) -> None:
        b = make()
        for bad in [None, 1, b"k", ["k"], ("k",)]:
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    b.try_acquire(bad, 0)  # type: ignore[arg-type]

    def test_list_key_does_not_crash_with_unhashable_error(self) -> None:
        b = make()
        with self.assertRaises(TypeError):
            b.available(["a", ["b"]], 0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().available("", 0)

    def test_cost_must_be_int(self) -> None:
        b = make()
        for bad in [None, 1.0, "1", [1], True]:
            with self.subTest(cost=bad):
                with self.assertRaises(TypeError):
                    b.try_acquire("k", 0, cost=bad)  # type: ignore[arg-type]

    def test_cost_must_be_positive(self) -> None:
        b = make()
        with self.assertRaises(ValueError):
            b.try_acquire("k", 0, cost=0)
        with self.assertRaises(ValueError):
            b.wait_time("k", 0, cost=-1)

    def test_cost_above_capacity_rejected_without_state_change(self) -> None:
        b = make(capacity=2)
        with self.assertRaises(ValueError):
            b.try_acquire("k", 0, cost=3)
        self.assertEqual(b.available("k", 0), 2)

    def test_policy_for_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            make().policy_for(3)  # type: ignore[arg-type]

    def test_failed_validation_leaves_no_bucket(self) -> None:
        b = make()
        with self.assertRaises(TypeError):
            b.try_acquire(1, 0)  # type: ignore[arg-type]
        self.assertEqual(b.snapshot(0), ())


class TestDataclasses(unittest.TestCase):
    def test_acquire_result_frozen(self) -> None:
        r = AcquireResult("k", True, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.allowed = False  # type: ignore[misc]

    def test_snapshot_frozen(self) -> None:
        b = make()
        b.try_acquire("k", 0)
        (s,) = b.snapshot(0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.available = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
