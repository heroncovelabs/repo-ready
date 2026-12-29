import dataclasses
import unittest

from repo_ready.d29a_token_bucket_111 import (
    AcquireResult,
    BucketPolicy,
    BucketState,
    Decision,
    TokenBucketLimiter,
    run_requests,
)


def policy(capacity: int = 3, amount: int = 1, period: int = 2) -> BucketPolicy:
    return BucketPolicy(capacity=capacity, refill_amount=amount, refill_period=period)


class TestBucketPolicy(unittest.TestCase):
    def test_valid_policy_is_frozen(self) -> None:
        p = policy()
        self.assertEqual((p.capacity, p.refill_amount, p.refill_period), (3, 1, 2))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.capacity = 9  # type: ignore[misc]

    def test_capacity_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(0, 1, 1)

    def test_refill_amount_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 0, 1)

    def test_refill_period_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(1, 1, 0)

    def test_policy_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(2.0, 1, 1)  # type: ignore[arg-type]

    def test_policy_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(True, 1, 1)  # type: ignore[arg-type]

    def test_policy_rejects_str(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(1, "1", 1)  # type: ignore[arg-type]

    def test_policy_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(None, 1, 1)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]

    def test_exposes_policy(self) -> None:
        p = policy()
        self.assertIs(TokenBucketLimiter(p).policy, p)


class TestTryAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_drains(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=3))
        results = [lim.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results], [2, 1, 0, 0])
        self.assertIsInstance(results[0], AcquireResult)

    def test_denied_reports_retry_after(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=1, amount=1, period=5))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        denied = lim.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 5)

    def test_allowed_has_zero_retry_after(self) -> None:
        lim = TokenBucketLimiter(policy())
        self.assertEqual(lim.try_acquire("a", 0).retry_after, 0)

    def test_refill_restores_tokens_over_time(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=2, amount=1, period=4))
        lim.try_acquire("a", 0)
        lim.try_acquire("a", 0)
        self.assertFalse(lim.try_acquire("a", 3).allowed)
        self.assertTrue(lim.try_acquire("a", 4).allowed)

    def test_refill_never_exceeds_capacity(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=2, amount=1, period=1))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 1000), 2)

    def test_partial_refill_accumulates_fractionally(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=5, amount=1, period=3))
        for _ in range(5):
            lim.try_acquire("a", 0)
        # 2 ticks = 2/3 token: not enough for one token yet.
        self.assertEqual(lim.available("a", 2), 0)
        self.assertEqual(lim.wait_time("a", 2), 1)
        # 3 ticks total = exactly one token.
        self.assertEqual(lim.available("a", 3), 1)

    def test_multi_token_cost(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=5))
        self.assertTrue(lim.try_acquire("a", 0, cost=4).allowed)
        denied = lim.try_acquire("a", 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 1)

    def test_cost_equal_to_capacity_allowed_on_full_bucket(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=3))
        self.assertTrue(lim.try_acquire("a", 0, cost=3).allowed)

    def test_keys_are_isolated(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=1))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_same_time_repeats_are_deterministic(self) -> None:
        first = [TokenBucketLimiter(policy()).try_acquire("k", 7) for _ in range(2)]
        self.assertEqual(first[0], first[1])

    def test_huge_time_values_are_exact(self) -> None:
        big = 10**30
        lim = TokenBucketLimiter(policy(capacity=2, amount=1, period=3))
        lim.try_acquire("a", big)
        lim.try_acquire("a", big)
        self.assertEqual(lim.wait_time("a", big), 3)
        self.assertEqual(lim.available("a", big + 3), 1)

    def test_huge_cost_within_capacity_is_exact(self) -> None:
        big_cap = 10**40
        lim = TokenBucketLimiter(BucketPolicy(big_cap, 1, 1))
        self.assertTrue(lim.try_acquire("a", 0, cost=big_cap).allowed)
        self.assertEqual(lim.wait_time("a", 0, cost=big_cap), big_cap)

    def test_zero_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy()).try_acquire("a", 0, cost=0)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy()).try_acquire("a", 0, cost=-1)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy(capacity=3)).try_acquire("a", 0, cost=4)

    def test_float_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).try_acquire("a", 0, cost=1.0)

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).try_acquire("a", 0, cost=True)

    def test_list_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).try_acquire("a", 0, cost=[1])


class TestInputValidation(unittest.TestCase):
    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy()).try_acquire("", 0)

    def test_non_str_key_rejected(self) -> None:
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    TokenBucketLimiter(policy()).try_acquire(bad, 0)

    def test_unhashable_key_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).available({"k": 1}, 0)

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy()).try_acquire("a", -1)

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).try_acquire("a", 1.5)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).try_acquire("a", False)

    def test_none_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).available("a", None)

    def test_time_going_backwards_rejected(self) -> None:
        lim = TokenBucketLimiter(policy())
        lim.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 9)

    def test_time_going_backwards_is_per_key(self) -> None:
        lim = TokenBucketLimiter(policy())
        lim.try_acquire("a", 10)
        self.assertTrue(lim.try_acquire("b", 1).allowed)

    def test_wait_time_validates_cost(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy(capacity=2)).wait_time("a", 0, cost=3)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_allowed(self) -> None:
        self.assertEqual(TokenBucketLimiter(policy()).wait_time("a", 0), 0)

    def test_rounds_up_partial_ticks(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=1, amount=2, period=5))
        lim.try_acquire("a", 0)
        # One token at 2 tokens / 5 ticks needs 2.5 ticks -> 3.
        self.assertEqual(lim.wait_time("a", 0), 3)

    def test_wait_time_is_consistent_with_acquire(self) -> None:
        def drained() -> TokenBucketLimiter:
            lim = TokenBucketLimiter(policy(capacity=4, amount=3, period=7))
            for _ in range(4):
                lim.try_acquire("a", 0)
            return lim

        wait = drained().wait_time("a", 0, cost=2)
        self.assertGreater(wait, 0)
        self.assertFalse(drained().try_acquire("a", wait - 1, cost=2).allowed)
        self.assertTrue(drained().try_acquire("a", wait, cost=2).allowed)

    def test_wait_time_does_not_consume(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=1))
        lim.try_acquire("a", 0)
        before = lim.wait_time("a", 0)
        self.assertEqual(lim.wait_time("a", 0), before)
        self.assertEqual(lim.available("a", 0), 0)


class TestAvailableAndSnapshot(unittest.TestCase):
    def test_available_does_not_consume(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=2))
        self.assertEqual(lim.available("a", 0), 2)
        self.assertEqual(lim.available("a", 0), 2)

    def test_snapshot_sorted_by_key(self) -> None:
        lim = TokenBucketLimiter(policy(capacity=3))
        lim.try_acquire("zeta", 0)
        lim.try_acquire("alpha", 0, cost=2)
        snap = lim.snapshot(0)
        self.assertEqual([s.key for s in snap], ["alpha", "zeta"])
        self.assertEqual([s.available for s in snap], [1, 2])
        self.assertIsInstance(snap[0], BucketState)

    def test_snapshot_empty(self) -> None:
        self.assertEqual(TokenBucketLimiter(policy()).snapshot(0), ())

    def test_snapshot_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy()).snapshot("0")


class TestRunRequests(unittest.TestCase):
    def test_empty_records_return_empty_list(self) -> None:
        self.assertEqual(run_requests(policy(), []), [])

    def test_decisions_in_input_order_processed_by_time(self) -> None:
        records = [
            {"key": "a", "now": 5},
            {"key": "a", "now": 0},
            {"key": "a", "now": 0},
            {"key": "a", "now": 0},
            {"key": "a", "now": 0},
        ]
        out = run_requests(policy(capacity=3, amount=1, period=10), records)
        self.assertEqual([d.index for d in out], [0, 1, 2, 3, 4])
        self.assertIsInstance(out[0], Decision)
        # Time 0 is processed first: three allowed, the fourth denied.  The
        # t=5 request then sees only half a token refilled, so it is denied.
        self.assertEqual([d.allowed for d in out], [False, True, True, True, False])
        self.assertEqual(out[0].retry_after, 5)
        self.assertEqual(out[4].retry_after, 10)

    def test_same_time_ties_keep_input_order(self) -> None:
        records = [{"key": "a", "now": 0}, {"key": "b", "now": 0}]
        out = run_requests(policy(capacity=1), records)
        self.assertEqual([d.key for d in out], ["a", "b"])
        self.assertTrue(all(d.allowed for d in out))

    def test_cost_defaults_to_one_and_is_recorded(self) -> None:
        out = run_requests(policy(capacity=5), [{"key": "a", "now": 0}, {"key": "a", "now": 0, "cost": 4}])
        self.assertEqual([d.cost for d in out], [1, 4])
        self.assertEqual([d.remaining for d in out], [4, 0])

    def test_deterministic_across_calls(self) -> None:
        records = [{"key": "x", "now": i % 3, "cost": 1 + i % 2} for i in range(12)]
        self.assertEqual(run_requests(policy(), records), run_requests(policy(), records))

    def test_accepts_generator(self) -> None:
        gen = ({"key": "a", "now": 0} for _ in range(2))
        self.assertEqual(len(run_requests(policy(capacity=5), gen)), 2)

    def test_record_not_mapping_rejected(self) -> None:
        for bad in ("a", ["a", 0], None, 3):
            with self.subTest(record=bad):
                with self.assertRaises(TypeError):
                    run_requests(policy(), [bad])

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"now": 0}])

    def test_missing_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "a"}])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "a", "now": 0, "extra": 1}])

    def test_unknown_field_rejected_even_with_bad_key_type(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": 5, "now": 0, "extra": 1}])

    def test_bad_key_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), [{"key": ["a"], "now": 0}])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "", "now": 0}])

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), [{"key": "a", "now": 1.0}])

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "a", "now": -3}])

    def test_bad_cost_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), [{"key": "a", "now": 0, "cost": "1"}])

    def test_zero_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "a", "now": 0, "cost": 0}])

    def test_cost_over_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_requests(policy(capacity=2), [{"key": "a", "now": 0, "cost": 3}])

    def test_invalid_record_rejected_before_any_replay(self) -> None:
        # The bad record is last; validation must reject the batch up front.
        with self.assertRaises(ValueError):
            run_requests(policy(), [{"key": "a", "now": 0}, {"key": "", "now": 0}])

    def test_bad_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests({"capacity": 1}, [])  # type: ignore[arg-type]

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), 5)  # type: ignore[arg-type]

    def test_records_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), "abc")  # type: ignore[arg-type]

    def test_records_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            run_requests(policy(), {"key": "a", "now": 0})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
