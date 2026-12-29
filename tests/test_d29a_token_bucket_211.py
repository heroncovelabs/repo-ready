import dataclasses
import unittest

from repo_ready.d29a_token_bucket_211 import (
    AcquireResult,
    BucketPolicy,
    BucketState,
    KeySnapshot,
    MultiKeyTokenBucket,
    refill_state,
)

P = BucketPolicy(capacity=3, refill_amount=1, refill_period=10)


class TestBucketPolicy(unittest.TestCase):
    def test_capacity_units(self) -> None:
        self.assertEqual(P.capacity_units, 30)

    def test_rejects_zero_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=0, refill_amount=1, refill_period=1)

    def test_rejects_zero_refill_amount(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_amount=0, refill_period=1)

    def test_rejects_zero_refill_period(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_amount=1, refill_period=0)

    def test_rejects_negative_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=-1, refill_amount=1, refill_period=1)

    def test_rejects_float_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=2.0, refill_amount=1, refill_period=1)  # type: ignore[arg-type]

    def test_rejects_bool_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=True, refill_amount=1, refill_period=1)  # type: ignore[arg-type]

    def test_rejects_string_refill_amount(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=1, refill_amount="1", refill_period=1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            P.capacity = 9  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_tokens_floor_division(self) -> None:
        self.assertEqual(BucketState(units=25, last_tick=0).tokens(P), 2)

    def test_rejects_negative_units(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(units=-1, last_tick=0)

    def test_rejects_float_last_tick(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(units=0, last_tick=1.5)  # type: ignore[arg-type]


class TestRefillState(unittest.TestCase):
    def test_exact_fractional_refill(self) -> None:
        state = BucketState(units=0, last_tick=0)
        state = refill_state(state, P, 5)
        self.assertEqual(state.units, 5)
        self.assertEqual(state.tokens(P), 0)
        state = refill_state(state, P, 10)
        self.assertEqual(state.tokens(P), 1)

    def test_caps_at_burst_ceiling(self) -> None:
        state = refill_state(BucketState(units=0, last_tick=0), P, 10_000)
        self.assertEqual(state.units, P.capacity_units)
        self.assertEqual(state.last_tick, 10_000)

    def test_same_tick_is_identity(self) -> None:
        state = BucketState(units=7, last_tick=4)
        self.assertIs(refill_state(state, P, 4), state)

    def test_backwards_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_state(BucketState(units=0, last_tick=5), P, 4)

    def test_wrong_state_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill_state((0, 0), P, 1)  # type: ignore[arg-type]

    def test_wrong_policy_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill_state(BucketState(0, 0), {"capacity": 1}, 1)  # type: ignore[arg-type]

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill_state(BucketState(0, 0), P, -1)

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill_state(BucketState(0, 0), P, 1.0)  # type: ignore[arg-type]


class TestAcquire(unittest.TestCase):
    def test_full_bucket_allows_burst_then_denies(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        results = [limiter.acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.tokens_remaining for r in results], [2, 1, 0, 0])
        self.assertEqual(results[3].retry_after, 10)

    def test_retry_after_is_exact_ceiling(self) -> None:
        policy = BucketPolicy(capacity=1, refill_amount=3, refill_period=10)
        limiter = MultiKeyTokenBucket(policy)
        self.assertTrue(limiter.acquire("a", 0).allowed)
        denied = limiter.acquire("a", 1)
        self.assertFalse(denied.allowed)
        # at tick 1 there are 3 units; need 10 -> ceil(7/3) = 3 ticks
        self.assertEqual(denied.retry_after, 3)
        self.assertFalse(limiter.acquire("a", 3).allowed)
        self.assertTrue(limiter.acquire("a", 4).allowed)

    def test_refill_restores_after_period(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        for _ in range(3):
            limiter.acquire("a", 0)
        self.assertFalse(limiter.acquire("a", 9).allowed)
        self.assertTrue(limiter.acquire("a", 10).allowed)

    def test_multi_cost_request(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        result = limiter.acquire("a", 0, cost=2)
        self.assertEqual(result, AcquireResult("a", True, 2, 1, 0))
        denied = limiter.acquire("a", 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 10)
        self.assertEqual(denied.tokens_remaining, 1)

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        limiter.acquire("a", 0, cost=2)
        limiter.acquire("a", 0, cost=2)
        self.assertEqual(limiter.snapshot(0)[0].tokens, 1)

    def test_keys_are_independent(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        for _ in range(3):
            limiter.acquire("a", 0)
        self.assertFalse(limiter.acquire("a", 0).allowed)
        self.assertTrue(limiter.acquire("b", 0).allowed)

    def test_override_policy_applies_to_key(self) -> None:
        small = BucketPolicy(capacity=1, refill_amount=1, refill_period=1)
        limiter = MultiKeyTokenBucket(P, overrides={"vip": small})
        self.assertEqual(limiter.policy_for("vip"), small)
        self.assertEqual(limiter.policy_for("other"), P)
        self.assertTrue(limiter.acquire("vip", 0).allowed)
        self.assertFalse(limiter.acquire("vip", 0).allowed)
        self.assertTrue(limiter.acquire("other", 0).allowed)

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 0, cost=4)

    def test_cost_zero_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 0, cost=0)

    def test_cost_bool_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.acquire("a", 0, cost=True)  # type: ignore[arg-type]

    def test_cost_list_rejected_as_type_error(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.acquire("a", 0, cost=[1])  # type: ignore[arg-type]

    def test_cost_huge_int_is_not_converted(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 0, cost=10**400)

    def test_empty_key_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.acquire("", 0)

    def test_list_key_rejected_as_type_error(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.acquire(["a"], 0)  # type: ignore[arg-type]

    def test_backwards_clock_for_key_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        limiter.acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 4)

    def test_bool_now_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.acquire("a", True)  # type: ignore[arg-type]

    def test_float_now_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.acquire("a", 1.0)  # type: ignore[arg-type]

    def test_negative_now_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.acquire("a", -1)


class TestEstimateWait(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        self.assertEqual(limiter.estimate_wait("a", 0), 0)

    def test_matches_acquire_retry_after(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        for _ in range(3):
            limiter.acquire("a", 0)
        estimate = limiter.estimate_wait("a", 2)
        self.assertEqual(estimate, limiter.acquire("a", 2).retry_after)
        self.assertEqual(estimate, 8)

    def test_does_not_consume_or_mutate(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        limiter.acquire("a", 0, cost=3)
        before = limiter.snapshot(0)
        limiter.estimate_wait("a", 5)
        self.assertEqual(limiter.snapshot(0), before)

    def test_unknown_key_starts_full(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        self.assertEqual(limiter.estimate_wait("new", 0, cost=3), 0)
        self.assertEqual(limiter.snapshot(0), ())

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            limiter.estimate_wait("a", 0, cost=9)

    def test_non_int_cost_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            limiter.estimate_wait("a", 0, cost="1")  # type: ignore[arg-type]


class TestSnapshotAndOrdering(unittest.TestCase):
    def test_empty_limiter_snapshot(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(P).snapshot(0), ())

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        limiter.acquire("zeta", 0)
        limiter.acquire("alpha", 0, cost=2)
        snap = limiter.snapshot(0)
        self.assertEqual([s.key for s in snap], ["alpha", "zeta"])
        self.assertEqual(snap[0], KeySnapshot("alpha", 1, 0))
        self.assertEqual(snap[1], KeySnapshot("zeta", 2, 0))

    def test_snapshot_refills_virtually(self) -> None:
        limiter = MultiKeyTokenBucket(P)
        limiter.acquire("a", 0, cost=3)
        self.assertEqual(limiter.snapshot(20)[0].tokens, 2)

    def test_snapshot_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(P).snapshot("0")  # type: ignore[arg-type]


class TestConstructorValidation(unittest.TestCase):
    def test_default_policy_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(P, overrides=[("a", P)])  # type: ignore[arg-type]

    def test_override_value_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(P, overrides={"a": 3})  # type: ignore[dict-item]

    def test_override_key_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(P, overrides={1: P})  # type: ignore[dict-item]

    def test_override_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(P, overrides={"": P})

    def test_empty_overrides_is_valid(self) -> None:
        limiter = MultiKeyTokenBucket(P, overrides={})
        self.assertEqual(limiter.policy_for("x"), P)


if __name__ == "__main__":
    unittest.main()
