import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_token_bucket_051 import (
    AcquireResult,
    BucketPolicy,
    BucketSnapshot,
    MultiKeyTokenBucket,
    simulate,
)

POLICY = BucketPolicy(capacity=3, refill_tokens=1, refill_period_ms=1000)


class TestBucketPolicy(unittest.TestCase):
    def test_fields_stored(self) -> None:
        p = BucketPolicy(capacity=5, refill_tokens=2, refill_period_ms=500)
        self.assertEqual((p.capacity, p.refill_tokens, p.refill_period_ms), (5, 2, 500))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            POLICY.capacity = 9  # type: ignore[misc]

    def test_capacity_minimum_boundary(self) -> None:
        self.assertEqual(BucketPolicy(1, 1, 1).capacity, 1)

    def test_capacity_below_minimum_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(0, 1, 1)

    def test_refill_tokens_below_minimum_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 0, 1)

    def test_refill_period_below_minimum_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 1, 0)

    def test_negative_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(-1, 1, 1)

    def test_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1.0, 1, 1)  # type: ignore[arg-type]

    def test_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(True, 1, 1)  # type: ignore[arg-type]

    def test_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy("3", 1, 1)  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1, None, 1)  # type: ignore[arg-type]


class TestBurstAndRefill(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        self.assertEqual(limiter.available("a", 0), 3)

    def test_burst_ceiling_then_refusal(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        results = [limiter.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])

    def test_refused_result_reports_retry_after(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        for _ in range(3):
            limiter.try_acquire("a", 0)
        refused = limiter.try_acquire("a", 0)
        self.assertEqual(refused, AcquireResult("a", False, 0, 1000))

    def test_refill_is_proportional(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        for _ in range(3):
            limiter.try_acquire("a", 0)
        self.assertEqual(limiter.available("a", 999), 0)
        self.assertEqual(limiter.available("a", 1000), 1)
        self.assertEqual(limiter.available("a", 2500), 2)

    def test_refill_capped_at_capacity(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        limiter.try_acquire("a", 0)
        self.assertEqual(limiter.available("a", 10**9), 3)

    def test_fractional_refill_accumulates_exactly(self) -> None:
        policy = BucketPolicy(capacity=10, refill_tokens=3, refill_period_ms=7)
        limiter = MultiKeyTokenBucket(policy)
        for _ in range(10):
            limiter.try_acquire("a", 0)
        # 1 token needs 7/3 ms; 2 tokens need 14/3 ms, so 5 ms gives 2 tokens.
        self.assertEqual(limiter.available("a", 4), 1)
        self.assertEqual(limiter.available("a", 5), 2)

    def test_multi_token_cost(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        self.assertTrue(limiter.try_acquire("a", 0, cost=3).allowed)
        self.assertFalse(limiter.try_acquire("a", 0, cost=1).allowed)

    def test_cost_equal_capacity_is_allowed_boundary(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=3), 0)

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(ValueError):
            limiter.wait_time_ms("a", 0, cost=4)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=4)

    def test_cost_zero_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=0)

    def test_cost_wrong_type_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=True)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        self.assertEqual(limiter.wait_time_ms("a", 0), 0)

    def test_ceiling_of_fractional_wait(self) -> None:
        policy = BucketPolicy(capacity=10, refill_tokens=3, refill_period_ms=7)
        limiter = MultiKeyTokenBucket(policy)
        for _ in range(10):
            limiter.try_acquire("a", 0)
        # need 1 token: 7/3 ms -> ceil 3 ms; need 2 tokens: 14/3 -> ceil 5 ms.
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=1), 3)
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=2), 5)

    def test_wait_time_is_exact_boundary(self) -> None:
        policy = BucketPolicy(capacity=10, refill_tokens=3, refill_period_ms=7)
        limiter = MultiKeyTokenBucket(policy)
        for _ in range(10):
            limiter.try_acquire("a", 0)
        wait = limiter.wait_time_ms("a", 0, cost=2)
        self.assertTrue(limiter.try_acquire("a", wait, cost=2).allowed)

    def test_wait_time_does_not_mutate(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        for _ in range(3):
            limiter.try_acquire("a", 0)
        before = limiter.snapshot()
        limiter.wait_time_ms("a", 500)
        limiter.available("a", 500)
        self.assertEqual(limiter.snapshot(), before)


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        for _ in range(3):
            limiter.try_acquire("a", 0)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("b", 0).allowed)
        self.assertEqual(limiter.available("b", 0), 2)

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        limiter.try_acquire("zeta", 5)
        limiter.try_acquire("alpha", 2)
        limiter.try_acquire("mid", 9)
        snap = limiter.snapshot()
        self.assertEqual([s.key for s in snap], ["alpha", "mid", "zeta"])
        self.assertEqual(snap[0], BucketSnapshot("alpha", 2, 2))

    def test_snapshot_empty(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(POLICY).snapshot(), ())

    def test_key_must_be_str(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(TypeError):
            limiter.try_acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.try_acquire(["a"], 0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(ValueError):
            limiter.try_acquire("", 0)

    def test_none_key_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(TypeError):
            limiter.available(None, 0)  # type: ignore[arg-type]


class TestClockValidation(unittest.TestCase):
    def test_clock_cannot_go_backwards_for_key(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        limiter.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 99)
        with self.assertRaises(ValueError):
            limiter.available("a", 99)

    def test_other_key_unaffected_by_clock_of_first(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        limiter.try_acquire("a", 100)
        self.assertEqual(limiter.available("b", 0), 3)

    def test_negative_now_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", -1)

    def test_float_now_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 1.5)  # type: ignore[arg-type]

    def test_start_ms_bounds_first_use(self) -> None:
        limiter = MultiKeyTokenBucket(POLICY, start_ms=1000)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 999)
        self.assertTrue(limiter.try_acquire("a", 1000).allowed)

    def test_start_ms_validated(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(POLICY, start_ms=-1)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(POLICY, start_ms="0")  # type: ignore[arg-type]

    def test_policy_must_be_bucket_policy(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_huge_integers_do_not_overflow(self) -> None:
        big = 10**400
        policy = BucketPolicy(capacity=big, refill_tokens=big, refill_period_ms=big)
        limiter = MultiKeyTokenBucket(policy)
        self.assertEqual(limiter.available("a", big), big)
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=big), 0)


class TestSimulate(unittest.TestCase):
    def test_replays_in_order(self) -> None:
        results = simulate(
            POLICY,
            [("a", 0, 1), ("a", 0, 1), ("b", 0, 3), ("a", 1000, 1)],
        )
        self.assertEqual([r.allowed for r in results], [True, True, True, True])
        self.assertEqual(results[-1].key, "a")

    def test_empty_requests(self) -> None:
        self.assertEqual(simulate(POLICY, []), ())

    def test_accepts_list_records(self) -> None:
        results = simulate(POLICY, [["a", 0, 1]])
        self.assertTrue(results[0].allowed)

    def test_malformed_record_rejected(self) -> None:
        for bad in ([("a", 0)], ("a", 0, 1, 2), "abc", 5, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    simulate(POLICY, [bad])

    def test_malformed_field_rejected(self) -> None:
        with self.assertRaises(TypeError):
            simulate(POLICY, [(["a"], 0, 1)])
        with self.assertRaises(ValueError):
            simulate(POLICY, [("", 0, 1)])

    def test_non_iterable_requests_rejected(self) -> None:
        with self.assertRaises(TypeError):
            simulate(POLICY, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            simulate(POLICY, "ab")  # type: ignore[arg-type]

    def test_bad_start_ms_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(POLICY, [], start_ms=-5)

    def test_result_type(self) -> None:
        (result,) = simulate(POLICY, [("a", 0, 1)])
        self.assertIsInstance(result, AcquireResult)
        self.assertEqual(result, AcquireResult("a", True, 2, 0))


if __name__ == "__main__":
    unittest.main()
