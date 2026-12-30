import unittest

from repo_ready.d30b_token_bucket_101 import (
    AcquireResult,
    BucketPolicy,
    BucketState,
    MultiKeyLimiter,
    acquire,
    new_bucket,
    policy_from_mapping,
    refill,
    wait_time,
)


def policy(key: str = "api", rate: float = 2.0, burst: float = 4.0) -> BucketPolicy:
    return BucketPolicy(key=key, rate_per_s=rate, burst=burst)


class TestBucketPolicy(unittest.TestCase):
    def test_happy_path_stores_fields_as_floats(self) -> None:
        p = BucketPolicy(key="api", rate_per_s=2, burst=4)
        self.assertEqual(p.key, "api")
        self.assertIsInstance(p.rate_per_s, float)
        self.assertIsInstance(p.burst, float)

    def test_key_accepts_allowed_characters(self) -> None:
        for key in ("a", "9lives", "team/svc:v1", "a.b_c-d", "x" * 128):
            with self.subTest(key=key):
                self.assertEqual(policy(key=key).key, key)

    def test_rejects_non_string_key(self) -> None:
        for key in (None, 1, b"api", ["api"]):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    policy(key=key)

    def test_rejects_malformed_key(self) -> None:
        for key in ("", " api", "api ", "_api", "a b", "api\n", "x" * 129, "ä"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    policy(key=key)

    def test_rejects_bool_rate_and_burst(self) -> None:
        with self.assertRaises(TypeError):
            policy(rate=True)
        with self.assertRaises(TypeError):
            policy(burst=True)

    def test_rejects_non_numeric_rate_and_burst(self) -> None:
        for value in ("2", None, [2], 2 + 0j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    policy(rate=value)
                with self.assertRaises(TypeError):
                    policy(burst=value)

    def test_rejects_non_finite_rate_and_burst(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(rate=value)
                with self.assertRaises(ValueError):
                    policy(burst=value)

    def test_huge_int_is_rejected_as_value_error_not_overflow(self) -> None:
        huge = 10**400
        with self.assertRaises(ValueError):
            policy(rate=huge)
        with self.assertRaises(ValueError):
            policy(burst=huge)

    def test_rejects_zero_and_negative_rate(self) -> None:
        for value in (0, 0.0, -1, -0.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(rate=value)

    def test_rejects_burst_below_one(self) -> None:
        for value in (0, 0.5, -3):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    policy(burst=value)


class TestBucketState(unittest.TestCase):
    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(key=1, tokens=1.0, updated_at=0.0)
        with self.assertRaises(TypeError):
            BucketState(key="api", tokens=True, updated_at=0.0)
        with self.assertRaises(TypeError):
            BucketState(key="api", tokens=1.0, updated_at="0")

    def test_rejects_negative_or_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(key="api", tokens=-0.1, updated_at=0.0)
        with self.assertRaises(ValueError):
            BucketState(key="api", tokens=1.0, updated_at=float("nan"))
        with self.assertRaises(ValueError):
            BucketState(key="api", tokens=float("inf"), updated_at=0.0)

    def test_rejects_malformed_key(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(key="bad key", tokens=1.0, updated_at=0.0)


class TestPolicyFromMapping(unittest.TestCase):
    def test_happy_path(self) -> None:
        p = policy_from_mapping({"key": "api", "rate_per_s": 2.0, "burst": 10})
        self.assertEqual(p, BucketPolicy(key="api", rate_per_s=2.0, burst=10.0))

    def test_rejects_non_mapping(self) -> None:
        for record in (None, ["api", 2, 10], ("api", 2.0, 10), "api"):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    policy_from_mapping(record)

    def test_rejects_missing_field(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping({"key": "api", "rate_per_s": 2.0})

    def test_rejects_unknown_field(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping({"key": "api", "rate_per_s": 2.0, "burst": 4, "extra": 1})

    def test_rejects_non_string_field_name_without_crashing(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping({"key": "api", "rate_per_s": 2.0, "burst": 4, 7: 1})

    def test_rejects_invalid_field_values(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"key": ["api"], "rate_per_s": 2.0, "burst": 4})
        with self.assertRaises(ValueError):
            policy_from_mapping({"key": "api", "rate_per_s": 0, "burst": 4})


class TestNewBucket(unittest.TestCase):
    def test_starts_full_at_now(self) -> None:
        state = new_bucket(policy(burst=5), now=3)
        self.assertEqual(state, BucketState(key="api", tokens=5.0, updated_at=3.0))

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            new_bucket("api", 0)
        with self.assertRaises(ValueError):
            new_bucket(policy(), -1)
        with self.assertRaises(TypeError):
            new_bucket(policy(), None)


class TestRefill(unittest.TestCase):
    def test_adds_rate_times_elapsed(self) -> None:
        p = policy(rate=2.0, burst=10.0)
        state = BucketState(key="api", tokens=1.0, updated_at=0.0)
        out = refill(p, state, 1.5)
        self.assertEqual(out.tokens, 4.0)
        self.assertEqual(out.updated_at, 1.5)

    def test_caps_at_burst_ceiling(self) -> None:
        p = policy(rate=2.0, burst=4.0)
        state = BucketState(key="api", tokens=3.0, updated_at=0.0)
        self.assertEqual(refill(p, state, 100.0).tokens, 4.0)

    def test_same_instant_changes_nothing(self) -> None:
        p = policy()
        state = BucketState(key="api", tokens=1.0, updated_at=5.0)
        self.assertEqual(refill(p, state, 5), state)

    def test_rejects_time_going_backwards(self) -> None:
        state = BucketState(key="api", tokens=1.0, updated_at=5.0)
        with self.assertRaises(ValueError):
            refill(policy(), state, 4.999)

    def test_rejects_mismatched_key(self) -> None:
        state = BucketState(key="other", tokens=1.0, updated_at=0.0)
        with self.assertRaises(ValueError):
            refill(policy(key="api"), state, 1.0)

    def test_rejects_wrong_types(self) -> None:
        state = BucketState(key="api", tokens=1.0, updated_at=0.0)
        with self.assertRaises(TypeError):
            refill({"key": "api"}, state, 1.0)
        with self.assertRaises(TypeError):
            refill(policy(), {"key": "api"}, 1.0)
        with self.assertRaises(TypeError):
            refill(policy(), state, "1")
        with self.assertRaises(ValueError):
            refill(policy(), state, float("nan"))


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        state = BucketState(key="api", tokens=2.0, updated_at=0.0)
        self.assertEqual(wait_time(policy(rate=1.0), state, 0.0, cost=2), 0.0)

    def test_deficit_divided_by_rate(self) -> None:
        state = BucketState(key="api", tokens=0.0, updated_at=0.0)
        self.assertEqual(wait_time(policy(rate=2.0), state, 0.0, cost=3), 1.5)

    def test_accounts_for_refill_since_state_time(self) -> None:
        state = BucketState(key="api", tokens=0.0, updated_at=0.0)
        self.assertEqual(wait_time(policy(rate=2.0), state, 0.5, cost=2), 0.5)

    def test_cost_default_is_one(self) -> None:
        state = BucketState(key="api", tokens=0.25, updated_at=0.0)
        self.assertEqual(wait_time(policy(rate=0.5), state, 0.0), 1.5)

    def test_rejects_cost_above_burst(self) -> None:
        state = BucketState(key="api", tokens=4.0, updated_at=0.0)
        with self.assertRaises(ValueError):
            wait_time(policy(burst=4.0), state, 0.0, cost=4.5)

    def test_rejects_invalid_cost(self) -> None:
        state = BucketState(key="api", tokens=4.0, updated_at=0.0)
        for cost in (0, -1, True, "1", float("nan")):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, ValueError)):
                    wait_time(policy(), state, 0.0, cost=cost)


class TestAcquire(unittest.TestCase):
    def test_allowed_consumes_tokens(self) -> None:
        p = policy(rate=1.0, burst=4.0)
        state = new_bucket(p, 0)
        result, new_state = acquire(p, state, 0, cost=3)
        self.assertEqual(result, AcquireResult("api", True, 3.0, 1.0, 0.0))
        self.assertEqual(new_state.tokens, 1.0)

    def test_denied_reports_wait_and_keeps_tokens(self) -> None:
        p = policy(rate=2.0, burst=4.0)
        state = BucketState(key="api", tokens=0.5, updated_at=0.0)
        result, new_state = acquire(p, state, 0.0, cost=2)
        self.assertFalse(result.allowed)
        self.assertEqual(result.tokens_after, 0.5)
        self.assertEqual(result.wait_s, 0.75)
        self.assertEqual(new_state.tokens, 0.5)

    def test_denied_still_advances_refill_clock(self) -> None:
        p = policy(rate=1.0, burst=4.0)
        state = BucketState(key="api", tokens=0.0, updated_at=0.0)
        _, new_state = acquire(p, state, 2.0, cost=4)
        self.assertEqual(new_state.updated_at, 2.0)
        self.assertEqual(new_state.tokens, 2.0)

    def test_exact_balance_is_allowed(self) -> None:
        p = policy(burst=4.0)
        state = BucketState(key="api", tokens=4.0, updated_at=0.0)
        result, new_state = acquire(p, state, 0.0, cost=4)
        self.assertTrue(result.allowed)
        self.assertEqual(new_state.tokens, 0.0)

    def test_burst_ceiling_limits_long_idle_periods(self) -> None:
        p = policy(rate=10.0, burst=3.0)
        state = BucketState(key="api", tokens=0.0, updated_at=0.0)
        result, drained = acquire(p, state, 1000.0, cost=3)
        self.assertTrue(result.allowed)
        self.assertEqual(drained.tokens, 0.0)
        result, _ = acquire(p, drained, 1000.0, cost=1)
        self.assertFalse(result.allowed)
        self.assertEqual(result.wait_s, 0.1)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            acquire(None, new_bucket(policy(), 0), 0)
        with self.assertRaises(TypeError):
            acquire(policy(), None, 0)
        with self.assertRaises(TypeError):
            acquire(policy(), new_bucket(policy(), 0), 0, cost=None)


class TestMultiKeyLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = MultiKeyLimiter(
            [
                policy("write", rate=1.0, burst=2.0),
                {"key": "read", "rate_per_s": 4.0, "burst": 8},
            ],
            now=0,
        )

    def test_keys_are_independent(self) -> None:
        self.assertTrue(self.limiter.acquire("write", 0).allowed)
        self.assertTrue(self.limiter.acquire("write", 0).allowed)
        self.assertFalse(self.limiter.acquire("write", 0).allowed)
        self.assertTrue(self.limiter.acquire("read", 0).allowed)

    def test_denied_then_refilled_after_wait(self) -> None:
        self.limiter.acquire("write", 0, cost=2)
        denied = self.limiter.acquire("write", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_s, 1.0)
        self.assertTrue(self.limiter.acquire("write", 1.0).allowed)

    def test_estimate_wait_does_not_consume(self) -> None:
        self.limiter.acquire("write", 0, cost=2)
        self.assertEqual(self.limiter.estimate_wait("write", 0.5), 0.5)
        self.assertEqual(self.limiter.estimate_wait("write", 0.5), 0.5)
        self.assertTrue(self.limiter.acquire("write", 1.0).allowed)

    def test_snapshot_is_sorted_by_key_and_refilled(self) -> None:
        self.limiter.acquire("write", 0, cost=2)
        states = self.limiter.snapshot(0.5)
        self.assertEqual([s.key for s in states], ["read", "write"])
        self.assertEqual(states[0].tokens, 8.0)
        self.assertEqual(states[1].tokens, 0.5)

    def test_snapshot_independent_of_construction_order(self) -> None:
        reversed_limiter = MultiKeyLimiter(
            [
                {"key": "read", "rate_per_s": 4.0, "burst": 8},
                policy("write", rate=1.0, burst=2.0),
            ],
            now=0,
        )
        self.assertEqual(self.limiter.snapshot(0), reversed_limiter.snapshot(0))

    def test_unknown_key_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.limiter.acquire("missing", 0)
        with self.assertRaises(KeyError):
            self.limiter.estimate_wait("missing", 0)

    def test_malformed_key_argument_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.limiter.acquire(None, 0)
        with self.assertRaises(ValueError):
            self.limiter.acquire("bad key", 0)

    def test_contains_and_len(self) -> None:
        self.assertEqual(len(self.limiter), 2)
        self.assertIn("read", self.limiter)
        self.assertNotIn("missing", self.limiter)
        self.assertNotIn(1, self.limiter)

    def test_time_must_not_go_backwards(self) -> None:
        self.limiter.acquire("write", 5)
        with self.assertRaises(ValueError):
            self.limiter.acquire("write", 4)

    def test_cost_above_burst_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.limiter.acquire("write", 0, cost=3)

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyLimiter([policy("a"), policy("a")], now=0)

    def test_policies_must_be_iterable_of_valid_records(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyLimiter(None, now=0)
        with self.assertRaises(TypeError):
            MultiKeyLimiter({"key": "a"}, now=0)
        with self.assertRaises(TypeError):
            MultiKeyLimiter(["a"], now=0)
        with self.assertRaises(ValueError):
            MultiKeyLimiter([{"key": "a", "rate_per_s": 1.0}], now=0)

    def test_empty_policies_is_valid(self) -> None:
        empty = MultiKeyLimiter([], now=0)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.snapshot(0), ())

    def test_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyLimiter([], now="0")
        with self.assertRaises(ValueError):
            self.limiter.snapshot(float("nan"))


if __name__ == "__main__":
    unittest.main()
