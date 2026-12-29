import dataclasses
import unittest

from repo_ready.d29a_token_bucket_061 import (
    VARIANT,
    AcquireResult,
    BucketPolicy,
    BucketState,
    TokenBucketLimiter,
    TokenRequest,
    refill,
    wait_ticks,
)


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy_fields(self) -> None:
        p = BucketPolicy(capacity=5, refill_tokens=2, refill_period=10)
        self.assertEqual((p.capacity, p.refill_tokens, p.refill_period), (5, 2, 10))

    def test_rejects_below_minimum(self) -> None:
        for field_name in ("capacity", "refill_tokens", "refill_period"):
            kwargs = {"capacity": 1, "refill_tokens": 1, "refill_period": 1}
            kwargs[field_name] = 0
            with self.subTest(field=field_name, value=0):
                with self.assertRaises(ValueError):
                    BucketPolicy(**kwargs)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(capacity=-1, refill_tokens=1, refill_period=1)

    def test_rejects_non_int_types(self) -> None:
        for bad in (1.0, "1", None, True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    BucketPolicy(capacity=bad, refill_tokens=1, refill_period=1)
                with self.assertRaises(TypeError):
                    BucketPolicy(capacity=1, refill_tokens=bad, refill_period=1)
                with self.assertRaises(TypeError):
                    BucketPolicy(capacity=1, refill_tokens=1, refill_period=bad)

    def test_accepts_very_large_ints(self) -> None:
        big = 10**400
        p = BucketPolicy(capacity=big, refill_tokens=1, refill_period=1)
        self.assertEqual(p.capacity, big)

    def test_is_frozen(self) -> None:
        p = BucketPolicy(capacity=1, refill_tokens=1, refill_period=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.capacity = 2  # type: ignore[misc]


class TestStateAndRequestValidation(unittest.TestCase):
    def test_state_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, last_tick=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=0, last_tick=-1)
        with self.assertRaises(TypeError):
            BucketState(tokens=0.5, last_tick=0)
        with self.assertRaises(TypeError):
            BucketState(tokens=0, last_tick=False)

    def test_request_defaults_cost_to_one(self) -> None:
        self.assertEqual(TokenRequest(key="a", now=0).cost, 1)

    def test_request_rejects_empty_or_non_str_key(self) -> None:
        with self.assertRaises(ValueError):
            TokenRequest(key="", now=0)
        for bad in (None, 1, b"a", ["a"]):
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    TokenRequest(key=bad, now=0)  # type: ignore[arg-type]

    def test_request_rejects_bad_now_and_cost(self) -> None:
        with self.assertRaises(ValueError):
            TokenRequest(key="a", now=-1)
        with self.assertRaises(TypeError):
            TokenRequest(key="a", now=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenRequest(key="a", now=0, cost=0)
        with self.assertRaises(TypeError):
            TokenRequest(key="a", now=0, cost=True)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BucketPolicy(capacity=5, refill_tokens=2, refill_period=10)

    def test_no_time_elapsed_changes_nothing(self) -> None:
        s = BucketState(tokens=1, last_tick=7)
        self.assertEqual(refill(self.policy, s, 7), s)

    def test_whole_periods_credited(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(refill(self.policy, s, 20), BucketState(tokens=4, last_tick=20))

    def test_partial_period_carries_over(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(refill(self.policy, s, 15), BucketState(tokens=2, last_tick=10))

    def test_caps_at_capacity_and_restarts_clock(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(refill(self.policy, s, 1000), BucketState(tokens=5, last_tick=1000))

    def test_huge_elapsed_time_is_fine(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(refill(self.policy, s, 10**30).tokens, 5)

    def test_rejects_clock_going_backwards(self) -> None:
        s = BucketState(tokens=0, last_tick=10)
        with self.assertRaises(ValueError):
            refill(self.policy, s, 9)

    def test_rejects_wrong_argument_types(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        with self.assertRaises(TypeError):
            refill({"capacity": 5}, s, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(self.policy, (0, 0), 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(self.policy, s, "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill(self.policy, s, -1)


class TestWaitTicks(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BucketPolicy(capacity=5, refill_tokens=2, refill_period=10)

    def test_zero_when_available(self) -> None:
        self.assertEqual(wait_ticks(self.policy, BucketState(3, 0), 0, 3), 0)

    def test_one_refill_needed(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(wait_ticks(self.policy, s, 0, 2), 10)

    def test_ceiling_division_of_refills(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        # need 5 tokens, 2 per refill -> 3 refills -> 30 ticks
        self.assertEqual(wait_ticks(self.policy, s, 0, 5), 30)

    def test_accounts_for_elapsed_time_in_period(self) -> None:
        s = BucketState(tokens=0, last_tick=0)
        self.assertEqual(wait_ticks(self.policy, s, 4, 2), 6)

    def test_cost_above_ceiling_raises(self) -> None:
        with self.assertRaises(ValueError):
            wait_ticks(self.policy, BucketState(5, 0), 0, 6)

    def test_rejects_bad_types(self) -> None:
        s = BucketState(5, 0)
        with self.assertRaises(TypeError):
            wait_ticks(self.policy, s, 0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wait_ticks(self.policy, s, 0, 0)


class TestLimiterHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BucketPolicy(capacity=3, refill_tokens=1, refill_period=10)
        self.limiter = TokenBucketLimiter(self.policy)

    def test_variant_constant(self) -> None:
        self.assertEqual(VARIANT, "d29a-061")

    def test_new_key_starts_full(self) -> None:
        self.assertEqual(self.limiter.available("a", 0), 3)

    def test_acquire_consumes_tokens(self) -> None:
        r = self.limiter.acquire("a", 0)
        self.assertEqual(r, AcquireResult("a", True, 2, 0))

    def test_burst_then_denied_with_retry_after(self) -> None:
        for _ in range(3):
            self.assertTrue(self.limiter.acquire("a", 0).allowed)
        r = self.limiter.acquire("a", 0)
        self.assertEqual(r, AcquireResult("a", False, 0, 10))

    def test_refill_allows_again_after_wait(self) -> None:
        for _ in range(3):
            self.limiter.acquire("a", 0)
        self.assertFalse(self.limiter.acquire("a", 9).allowed)
        self.assertTrue(self.limiter.acquire("a", 10).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        self.limiter.acquire("a", 0, cost=3)
        r = self.limiter.acquire("a", 0, cost=1)
        self.assertFalse(r.allowed)
        self.assertEqual(self.limiter.available("a", 10), 1)

    def test_keys_are_independent(self) -> None:
        self.limiter.acquire("a", 0, cost=3)
        self.assertTrue(self.limiter.acquire("b", 0, cost=3).allowed)

    def test_keys_sorted_and_reset(self) -> None:
        self.limiter.acquire("b", 0)
        self.limiter.acquire("a", 0)
        self.assertEqual(self.limiter.keys(), ("a", "b"))
        self.limiter.reset("a")
        self.assertEqual(self.limiter.keys(), ("b",))
        self.assertIsNone(self.limiter.state("a"))
        self.assertEqual(self.limiter.available("a", 0), 3)

    def test_reset_unknown_key_is_noop(self) -> None:
        self.limiter.reset("missing")
        self.assertEqual(self.limiter.keys(), ())

    def test_wait_time_does_not_consume(self) -> None:
        self.limiter.acquire("a", 0, cost=3)
        self.assertEqual(self.limiter.wait_time("a", 0), 10)
        self.assertEqual(self.limiter.wait_time("a", 5), 5)
        self.assertEqual(self.limiter.available("a", 5), 0)

    def test_wait_time_for_unseen_key_is_zero(self) -> None:
        self.assertEqual(self.limiter.wait_time("new", 0, cost=3), 0)

    def test_state_reflects_stored_bucket(self) -> None:
        self.limiter.acquire("a", 0)
        self.assertEqual(self.limiter.state("a"), BucketState(tokens=2, last_tick=0))

    def test_batch_results_in_request_order(self) -> None:
        reqs = [
            TokenRequest("b", 0, 3),
            TokenRequest("a", 0, 1),
            TokenRequest("b", 0, 1),
            TokenRequest("a", 0, 2),
        ]
        results = self.limiter.acquire_batch(reqs)
        self.assertEqual(
            [(r.key, r.allowed) for r in results],
            [("b", True), ("a", True), ("b", False), ("a", True)],
        )
        self.assertIsInstance(results, tuple)

    def test_batch_empty_is_empty_tuple(self) -> None:
        self.assertEqual(self.limiter.acquire_batch([]), ())
        self.assertEqual(self.limiter.acquire_batch(()), ())

    def test_batch_accepts_list_and_tuple_only(self) -> None:
        with self.assertRaises(TypeError):
            self.limiter.acquire_batch("ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.limiter.acquire_batch(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.limiter.acquire_batch({TokenRequest("a", 0)})  # type: ignore[arg-type]


class TestLimiterEdgeCases(unittest.TestCase):
    def test_capacity_one_boundary(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(1, 1, 5))
        self.assertTrue(lim.acquire("a", 0).allowed)
        r = lim.acquire("a", 0)
        self.assertEqual(r.retry_after, 5)
        self.assertTrue(lim.acquire("a", 5).allowed)

    def test_cost_equal_to_ceiling_allowed(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        self.assertTrue(lim.acquire("a", 0, cost=4).allowed)

    def test_cost_above_ceiling_rejected_without_state_change(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        with self.assertRaises(ValueError):
            lim.acquire("a", 0, cost=5)
        self.assertEqual(lim.keys(), ())

    def test_batch_cost_above_ceiling_changes_nothing(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        lim.acquire("a", 0, cost=2)
        before = lim.state("a")
        with self.assertRaises(ValueError):
            lim.acquire_batch([TokenRequest("a", 0, 1), TokenRequest("b", 0, 9)])
        self.assertEqual(lim.state("a"), before)
        self.assertIsNone(lim.state("b"))

    def test_batch_backwards_clock_changes_nothing(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        lim.acquire("a", 10, cost=2)
        before = lim.state("a")
        with self.assertRaises(ValueError):
            lim.acquire_batch([TokenRequest("b", 10, 1), TokenRequest("a", 3, 1)])
        self.assertEqual(lim.state("a"), before)
        self.assertIsNone(lim.state("b"))

    def test_backwards_clock_on_single_key_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        lim.acquire("a", 10)
        with self.assertRaises(ValueError):
            lim.acquire("a", 9)

    def test_batch_rejects_non_request_records(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        for bad in (("a", 0, 1), None, {"key": "a"}, ["a", 0, 1]):
            with self.subTest(record=bad):
                with self.assertRaises(TypeError):
                    lim.acquire_batch([TokenRequest("a", 0), bad])  # type: ignore[list-item]
        self.assertEqual(lim.keys(), ())

    def test_unhashable_record_does_not_break_batch_validation(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        with self.assertRaises(TypeError):
            lim.acquire_batch([[1, 2], TokenRequest("a", 0)])  # type: ignore[list-item]

    def test_limiter_rejects_bad_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]

    def test_limiter_rejects_bad_key_and_args(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(4, 1, 1))
        with self.assertRaises(ValueError):
            lim.acquire("", 0)
        with self.assertRaises(TypeError):
            lim.acquire(7, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.acquire("a", 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lim.acquire("a", -1)
        with self.assertRaises(TypeError):
            lim.acquire("a", 0, cost=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.available(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.wait_time("a", 0, cost=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.state(["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.reset(b"a")  # type: ignore[arg-type]

    def test_huge_time_values_do_not_overflow(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(2, 1, 3))
        lim.acquire("a", 0, cost=2)
        big = 10**40
        self.assertEqual(lim.available("a", big), 2)
        self.assertTrue(lim.acquire("a", big).allowed)

    def test_wait_estimate_is_exact(self) -> None:
        lim = TokenBucketLimiter(BucketPolicy(10, 3, 7))
        lim.acquire("a", 0, cost=10)
        wait = lim.wait_time("a", 0, cost=8)
        self.assertFalse(lim.acquire("a", wait - 1, cost=8).allowed)
        self.assertTrue(lim.acquire("a", wait, cost=8).allowed)

    def test_deterministic_replay(self) -> None:
        policy = BucketPolicy(3, 1, 4)
        reqs = [TokenRequest(k, t, 1) for t, k in enumerate("abcabcaaa")]
        runs = []
        for _ in range(2):
            runs.append(TokenBucketLimiter(policy).acquire_batch(reqs))
        self.assertEqual(runs[0], runs[1])

    def test_dataclasses_are_frozen(self) -> None:
        r = AcquireResult("a", True, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.allowed = False  # type: ignore[misc]
        t = TokenRequest("a", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            t.now = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
