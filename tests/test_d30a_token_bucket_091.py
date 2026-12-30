import dataclasses
import unittest

from repo_ready.d30a_token_bucket_091 import (
    AcquireResult,
    BatchRequest,
    BucketPolicy,
    BucketState,
    KeySnapshot,
    MultiKeyTokenBucket,
    acquire,
    refill,
    wait_time_ms,
)

# capacity 4, 1 token every 1000 ms
P = BucketPolicy(capacity=4, refill_tokens=1, refill_period_ms=1000)
FULL = BucketState(tokens=4, carry=0, updated_ms=0)


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_is_frozen(self) -> None:
        self.assertEqual(P.capacity, 4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            P.capacity = 5  # type: ignore[misc]

    def test_capacity_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=4.0, refill_tokens=1, refill_period_ms=1)

    def test_capacity_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=True, refill_tokens=1, refill_period_ms=1)

    def test_capacity_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=0, refill_tokens=1, refill_period_ms=1)

    def test_refill_tokens_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_tokens=0, refill_period_ms=1)

    def test_refill_tokens_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=1, refill_tokens="1", refill_period_ms=1)  # type: ignore[arg-type]

    def test_refill_period_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=1, refill_tokens=1, refill_period_ms=0)

    def test_refill_period_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(capacity=1, refill_tokens=1, refill_period_ms=1.5)  # type: ignore[arg-type]


class TestStateValidation(unittest.TestCase):
    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, carry=0, updated_ms=0)

    def test_negative_carry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=0, carry=-1, updated_ms=0)

    def test_updated_ms_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=0, carry=0, updated_ms=None)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def test_no_time_no_change(self) -> None:
        self.assertEqual(refill(BucketState(2, 0, 500), P, 500), BucketState(2, 0, 500))

    def test_whole_tokens_added(self) -> None:
        self.assertEqual(refill(BucketState(0, 0, 0), P, 2000), BucketState(2, 0, 2000))

    def test_fractional_progress_carried(self) -> None:
        s = refill(BucketState(0, 0, 0), P, 1500)
        self.assertEqual(s, BucketState(1, 500, 1500))
        s = refill(s, P, 2000)
        self.assertEqual(s, BucketState(2, 0, 2000))

    def test_many_small_steps_equal_one_big_step(self) -> None:
        state = BucketState(0, 0, 0)
        for t in range(1, 3001):
            state = refill(state, P, t)
        self.assertEqual(state, refill(BucketState(0, 0, 0), P, 3000))
        self.assertEqual(state.tokens, 3)

    def test_capped_at_capacity_and_carry_reset(self) -> None:
        self.assertEqual(refill(BucketState(0, 0, 0), P, 100000), BucketState(4, 0, 100000))

    def test_full_bucket_stays_full(self) -> None:
        self.assertEqual(refill(FULL, P, 50), BucketState(4, 0, 50))

    def test_rate_greater_than_one_per_period(self) -> None:
        fast = BucketPolicy(capacity=10, refill_tokens=3, refill_period_ms=10)
        self.assertEqual(refill(BucketState(0, 0, 0), fast, 10), BucketState(3, 0, 10))
        self.assertEqual(refill(BucketState(0, 0, 0), fast, 5), BucketState(1, 5, 5))

    def test_time_going_backwards_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(0, 0, 100), P, 99)

    def test_now_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            refill(FULL, P, 1.0)  # type: ignore[arg-type]

    def test_now_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            refill(FULL, P, True)  # type: ignore[arg-type]

    def test_now_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill(FULL, P, -1)

    def test_huge_integer_handled_exactly(self) -> None:
        big = 10**30
        self.assertEqual(refill(BucketState(0, 0, 0), P, big), BucketState(4, 0, big))

    def test_wrong_state_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill((0, 0, 0), P, 1)  # type: ignore[arg-type]

    def test_wrong_policy_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill(FULL, {"capacity": 4}, 1)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(wait_time_ms(FULL, P, 4, 0), 0)

    def test_waits_for_one_token(self) -> None:
        empty = BucketState(0, 0, 0)
        self.assertEqual(wait_time_ms(empty, P, 1, 0), 1000)

    def test_accounts_for_carry(self) -> None:
        s = BucketState(0, 600, 0)
        self.assertEqual(wait_time_ms(s, P, 1, 0), 400)

    def test_elapsed_time_is_subtracted(self) -> None:
        empty = BucketState(0, 0, 0)
        self.assertEqual(wait_time_ms(empty, P, 2, 500), 1500)

    def test_cost_above_capacity_is_none(self) -> None:
        self.assertIsNone(wait_time_ms(FULL, P, 5, 0))

    def test_rounds_up_to_whole_millisecond(self) -> None:
        slow = BucketPolicy(capacity=2, refill_tokens=3, refill_period_ms=10)
        # need 1 token: 10 units; 3 units per ms -> ceil(10/3) = 4 ms
        self.assertEqual(wait_time_ms(BucketState(0, 0, 0), slow, 1, 0), 4)

    def test_wait_is_exact_boundary(self) -> None:
        empty = BucketState(0, 0, 0)
        w = wait_time_ms(empty, P, 3, 0)
        self.assertEqual(w, 3000)
        self.assertEqual(refill(empty, P, w - 1).tokens, 2)
        self.assertEqual(refill(empty, P, w).tokens, 3)

    def test_cost_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(FULL, P, 0, 0)
        with self.assertRaises(TypeError):
            wait_time_ms(FULL, P, 1.0, 0)  # type: ignore[arg-type]

    def test_does_not_mutate_state(self) -> None:
        s = BucketState(0, 0, 0)
        wait_time_ms(s, P, 1, 5000)
        self.assertEqual(s, BucketState(0, 0, 0))


class TestAcquire(unittest.TestCase):
    def test_grants_and_debits(self) -> None:
        r = acquire(FULL, P, 3, 0)
        self.assertEqual(r, AcquireResult(True, BucketState(1, 0, 0), 0))

    def test_denies_with_retry_after(self) -> None:
        r = acquire(BucketState(1, 0, 0), P, 3, 0)
        self.assertFalse(r.allowed)
        self.assertEqual(r.retry_after_ms, 2000)
        self.assertEqual(r.state, BucketState(1, 0, 0))

    def test_denied_request_does_not_consume(self) -> None:
        r = acquire(BucketState(1, 0, 0), P, 2, 0)
        self.assertFalse(r.allowed)
        self.assertEqual(r.state.tokens, 1)

    def test_cost_over_burst_is_never_granted(self) -> None:
        r = acquire(FULL, P, 5, 0)
        self.assertFalse(r.allowed)
        self.assertIsNone(r.retry_after_ms)

    def test_refill_applied_before_decision(self) -> None:
        r = acquire(BucketState(0, 0, 0), P, 1, 1000)
        self.assertTrue(r.allowed)
        self.assertEqual(r.state, BucketState(0, 0, 1000))

    def test_exact_balance_is_granted(self) -> None:
        r = acquire(BucketState(2, 0, 0), P, 2, 0)
        self.assertTrue(r.allowed)
        self.assertEqual(r.state.tokens, 0)

    def test_burst_then_sustained_rate(self) -> None:
        state = FULL
        granted = []
        for t in range(0, 6000, 500):
            r = acquire(state, P, 1, t)
            granted.append(r.allowed)
            state = r.state
        # burst of 4 plus one refilled token per second: 4 + 3 grants by t=3000,
        # then one more grant at t=4000 and t=5000.
        self.assertEqual(
            granted,
            [True] * 7 + [False, True, False, True, False],
        )

    def test_now_must_not_precede_state(self) -> None:
        with self.assertRaises(ValueError):
            acquire(BucketState(0, 0, 10), P, 1, 5)

    def test_cost_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            acquire(FULL, P, "1", 0)  # type: ignore[arg-type]


class TestMultiKeyTokenBucket(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        b = MultiKeyTokenBucket(P)
        for _ in range(4):
            self.assertTrue(b.try_acquire("a", 1, 0).allowed)
        self.assertFalse(b.try_acquire("a", 1, 0).allowed)
        self.assertTrue(b.try_acquire("b", 1, 0).allowed)

    def test_new_key_starts_full(self) -> None:
        b = MultiKeyTokenBucket(P)
        self.assertEqual(b.wait_time_ms("new", 4, 0), 0)

    def test_wait_time_does_not_consume(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("k", 4, 0)
        self.assertEqual(b.wait_time_ms("k", 2, 0), 2000)
        self.assertEqual(b.wait_time_ms("k", 2, 0), 2000)
        self.assertEqual(b.wait_time_ms("k", 5, 0), None)

    def test_retry_after_matches_wait_time(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("k", 4, 0)
        denied = b.try_acquire("k", 2, 500)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 1500)
        self.assertTrue(b.try_acquire("k", 2, 2000).allowed)

    def test_backwards_time_per_key_rejected(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("k", 1, 100)
        with self.assertRaises(ValueError):
            b.try_acquire("k", 1, 50)

    def test_other_key_may_use_earlier_time(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("k", 1, 100)
        self.assertTrue(b.try_acquire("other", 1, 50).allowed)

    def test_invalid_key_rejected(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            b.try_acquire(1, 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            b.try_acquire("", 1, 0)
        with self.assertRaises(TypeError):
            b.try_acquire(["k"], 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            b.wait_time_ms(None, 1, 0)  # type: ignore[arg-type]

    def test_invalid_cost_rejected_without_creating_key(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            b.try_acquire("k", 0, 0)
        self.assertEqual(b.keys(), ())

    def test_invalid_now_rejected(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            b.try_acquire("k", 1, "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            b.try_acquire("k", 1, -5)

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_snapshot_sorted_and_refilled(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("zeta", 4, 0)
        b.try_acquire("alpha", 1, 0)
        snap = b.snapshot(2000)
        self.assertEqual(
            snap,
            (
                KeySnapshot(key="alpha", tokens=4, updated_ms=2000),
                KeySnapshot(key="zeta", tokens=2, updated_ms=2000),
            ),
        )
        # snapshot does not change stored state
        self.assertEqual(b.snapshot(2000), snap)

    def test_snapshot_rejects_backwards_time(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("k", 1, 1000)
        with self.assertRaises(ValueError):
            b.snapshot(999)

    def test_keys_sorted(self) -> None:
        b = MultiKeyTokenBucket(P)
        for k in ["c", "a", "b"]:
            b.try_acquire(k, 1, 0)
        self.assertEqual(b.keys(), ("a", "b", "c"))

    def test_batch_results_in_request_order(self) -> None:
        b = MultiKeyTokenBucket(P)
        out = b.try_acquire_batch([("b", 4), ("a", 1), ("b", 1), BatchRequest("a", 3)], 0)
        self.assertEqual([k for k, _ in out], ["b", "a", "b", "a"])
        self.assertEqual([r.allowed for _, r in out], [True, True, False, True])
        self.assertEqual(out[2][1].retry_after_ms, 1000)

    def test_batch_empty_is_empty_tuple(self) -> None:
        b = MultiKeyTokenBucket(P)
        self.assertEqual(b.try_acquire_batch([], 0), ())

    def test_batch_malformed_record_applies_nothing(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            b.try_acquire_batch([("a", 1), ("b",)], 0)
        self.assertEqual(b.keys(), ())

    def test_batch_bad_cost_applies_nothing(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(ValueError):
            b.try_acquire_batch([("a", 1), ("b", 0)], 0)
        self.assertEqual(b.keys(), ())

    def test_batch_rejects_list_record_and_wrong_types(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            b.try_acquire_batch([["a", 1]], 0)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            b.try_acquire_batch([(1, 1)], 0)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            b.try_acquire_batch([("a", 1.0)], 0)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            b.try_acquire_batch("ab", 0)

    def test_batch_rejects_mapping_input(self) -> None:
        b = MultiKeyTokenBucket(P)
        with self.assertRaises(TypeError):
            b.try_acquire_batch({"a": 1}, 0)  # type: ignore[arg-type]

    def test_batch_rejects_backwards_time_before_applying(self) -> None:
        b = MultiKeyTokenBucket(P)
        b.try_acquire("a", 1, 500)
        with self.assertRaises(ValueError):
            b.try_acquire_batch([("b", 1), ("a", 1)], 100)
        self.assertEqual(b.keys(), ("a",))

    def test_batch_request_validation(self) -> None:
        with self.assertRaises(ValueError):
            BatchRequest(key="", cost=1)
        with self.assertRaises(TypeError):
            BatchRequest(key="a", cost=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
