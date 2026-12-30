import dataclasses
import unittest

from repo_ready.d30a_token_bucket_071 import (
    AcquireResult,
    BucketPolicy,
    BucketState,
    MultiKeyTokenBucket,
    refill_tokens,
    wait_seconds,
)


def bucket(rate: float = 1.0, burst: float = 3.0) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(BucketPolicy(rate=rate, burst=burst))


class TestPolicyAndState(unittest.TestCase):
    def test_policy_stores_floats(self) -> None:
        policy = BucketPolicy(rate=2, burst=5)
        self.assertEqual((policy.rate, policy.burst), (2.0, 5.0))
        self.assertIsInstance(policy.rate, float)

    def test_policy_is_frozen(self) -> None:
        policy = BucketPolicy(rate=1, burst=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.rate = 2  # type: ignore[misc]

    def test_policy_rejects_zero_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(rate=0, burst=1)

    def test_policy_rejects_negative_burst(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(rate=1, burst=-1)

    def test_policy_rejects_nan_and_infinity(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(rate=float("nan"), burst=1)
        with self.assertRaises(ValueError):
            BucketPolicy(rate=1, burst=float("inf"))

    def test_policy_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(rate=True, burst=1)

    def test_policy_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            BucketPolicy(rate="1", burst=1)  # type: ignore[arg-type]

    def test_policy_rejects_too_large_int(self) -> None:
        with self.assertRaises(ValueError):
            BucketPolicy(rate=10**400, burst=1)

    def test_state_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.5, updated_at=0)

    def test_state_rejects_non_number_time(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=1, updated_at=None)  # type: ignore[arg-type]


class TestRefillMath(unittest.TestCase):
    def test_refill_adds_rate_times_elapsed(self) -> None:
        self.assertEqual(refill_tokens(1.0, 2.0, BucketPolicy(rate=0.5, burst=10)), 2.0)

    def test_refill_caps_at_burst(self) -> None:
        self.assertEqual(refill_tokens(2.0, 100.0, BucketPolicy(rate=1, burst=3)), 3.0)

    def test_refill_zero_elapsed_is_identity(self) -> None:
        self.assertEqual(refill_tokens(1.5, 0, BucketPolicy(rate=1, burst=3)), 1.5)

    def test_refill_rejects_negative_elapsed(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1, -1, BucketPolicy(rate=1, burst=3))

    def test_refill_rejects_wrong_policy_type(self) -> None:
        with self.assertRaises(TypeError):
            refill_tokens(1, 1, {"rate": 1, "burst": 3})  # type: ignore[arg-type]

    def test_refill_overflow_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(1, 1e308, BucketPolicy(rate=1e308, burst=3))

    def test_wait_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_seconds(2, 2, BucketPolicy(rate=1, burst=3)), 0.0)

    def test_wait_is_deficit_over_rate(self) -> None:
        self.assertEqual(wait_seconds(0.5, 2, BucketPolicy(rate=0.5, burst=3)), 3.0)

    def test_wait_rejects_cost_above_burst(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(0, 4, BucketPolicy(rate=1, burst=3))

    def test_wait_rejects_zero_cost(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(1, 0, BucketPolicy(rate=1, burst=3))

    def test_wait_overflow_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wait_seconds(0, 1e300, BucketPolicy(rate=1e-300, burst=1e300))


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = bucket(rate=1, burst=3)
        self.assertEqual(limiter.available("a", 0), 3.0)

    def test_burst_ceiling_then_denial(self) -> None:
        limiter = bucket(rate=1, burst=3)
        results = [limiter.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[2].remaining, 0.0)

    def test_denied_result_reports_retry_after(self) -> None:
        limiter = bucket(rate=2, burst=1)
        limiter.try_acquire("a", 0)
        denied = limiter.try_acquire("a", 0)
        self.assertIsInstance(denied, AcquireResult)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 0.5)

    def test_allowed_result_has_zero_retry_after(self) -> None:
        result = bucket().try_acquire("a", 0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.retry_after, 0.0)
        self.assertEqual(result.key, "a")

    def test_refill_restores_tokens_over_time(self) -> None:
        limiter = bucket(rate=1, burst=2)
        limiter.try_acquire("a", 0)
        limiter.try_acquire("a", 0)
        self.assertFalse(limiter.try_acquire("a", 0.5).allowed)
        self.assertTrue(limiter.try_acquire("a", 1.0).allowed)

    def test_partial_refill_never_exceeds_burst(self) -> None:
        limiter = bucket(rate=1, burst=2)
        limiter.try_acquire("a", 0)
        self.assertEqual(limiter.available("a", 1000), 2.0)

    def test_keys_are_independent(self) -> None:
        limiter = bucket(rate=1, burst=1)
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("b", 0).allowed)

    def test_variable_cost(self) -> None:
        limiter = bucket(rate=1, burst=5)
        self.assertTrue(limiter.try_acquire("a", 0, cost=3).allowed)
        self.assertFalse(limiter.try_acquire("a", 0, cost=3).allowed)
        self.assertTrue(limiter.try_acquire("a", 0, cost=2).allowed)

    def test_cost_equal_to_burst_is_allowed_on_full_bucket(self) -> None:
        self.assertTrue(bucket(rate=1, burst=3).try_acquire("a", 0, cost=3).allowed)

    def test_denial_does_not_consume_tokens(self) -> None:
        limiter = bucket(rate=1, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        self.assertFalse(limiter.try_acquire("a", 0.5, cost=2).allowed)
        self.assertEqual(limiter.available("a", 0.5), 0.5)

    def test_cost_above_burst_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bucket(rate=1, burst=3).try_acquire("a", 0, cost=4)

    def test_time_moving_backwards_rejected(self) -> None:
        limiter = bucket()
        limiter.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 9)

    def test_time_moving_backwards_is_per_key(self) -> None:
        limiter = bucket()
        limiter.try_acquire("a", 10)
        self.assertTrue(limiter.try_acquire("b", 1).allowed)


class TestQueries(unittest.TestCase):
    def test_query_does_not_record_key(self) -> None:
        limiter = bucket()
        limiter.available("ghost", 0)
        limiter.wait_time("ghost", 0)
        self.assertEqual(limiter.keys(), ())

    def test_wait_time_for_empty_bucket(self) -> None:
        limiter = bucket(rate=2, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        self.assertEqual(limiter.wait_time("a", 0), 0.5)
        self.assertEqual(limiter.wait_time("a", 0.25), 0.25)
        self.assertEqual(limiter.wait_time("a", 0.5), 0.0)

    def test_wait_time_with_cost(self) -> None:
        limiter = bucket(rate=1, burst=4)
        limiter.try_acquire("a", 0, cost=4)
        self.assertEqual(limiter.wait_time("a", 0, cost=3), 3.0)

    def test_wait_time_for_unseen_key_is_zero(self) -> None:
        self.assertEqual(bucket().wait_time("new", 5), 0.0)

    def test_wait_time_cost_above_burst_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bucket(burst=2).wait_time("a", 0, cost=3)

    def test_keys_sorted(self) -> None:
        limiter = bucket()
        for key in ("zeta", "alpha", "mid"):
            limiter.try_acquire(key, 0)
        self.assertEqual(limiter.keys(), ("alpha", "mid", "zeta"))

    def test_reset_single_key(self) -> None:
        limiter = bucket(rate=1, burst=1)
        limiter.try_acquire("a", 0)
        limiter.try_acquire("b", 0)
        limiter.reset("a")
        self.assertEqual(limiter.keys(), ("b",))
        self.assertTrue(limiter.try_acquire("a", 0).allowed)

    def test_reset_all_keys(self) -> None:
        limiter = bucket()
        limiter.try_acquire("a", 0)
        limiter.try_acquire("b", 0)
        limiter.reset()
        self.assertEqual(limiter.keys(), ())


class TestInvalidInputs(unittest.TestCase):
    def test_limiter_requires_policy_instance(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"rate": 1, "burst": 1})  # type: ignore[arg-type]

    def test_key_must_be_string(self) -> None:
        limiter = bucket()
        for bad in (None, 1, ["a"], ("a",), b"a"):
            with self.subTest(key=bad), self.assertRaises(TypeError):
                limiter.try_acquire(bad, 0)

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("", 0)

    def test_reset_rejects_non_string_key(self) -> None:
        limiter = bucket()
        limiter.try_acquire("a", 0)
        with self.assertRaises(TypeError):
            limiter.reset(["a"])  # type: ignore[arg-type]

    def test_now_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire("a", "0")
        with self.assertRaises(TypeError):
            bucket().available("a", None)

    def test_now_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("a", float("inf"))
        with self.assertRaises(ValueError):
            bucket().wait_time("a", float("nan"))

    def test_now_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("a", 10**400)

    def test_now_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire("a", True)

    def test_cost_must_be_positive_number(self) -> None:
        limiter = bucket()
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=0)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=[1])
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=False)

    def test_cost_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("a", 0, cost=10**400)

    def test_available_rejects_bad_key(self) -> None:
        with self.assertRaises(ValueError):
            bucket().available("", 0)

    def test_wait_time_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            bucket().wait_time("a", [0])

    def test_invalid_call_does_not_change_state(self) -> None:
        limiter = bucket(rate=1, burst=2)
        limiter.try_acquire("a", 0)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 1, cost=99)
        self.assertEqual(limiter.available("a", 0), 1.0)


if __name__ == "__main__":
    unittest.main()
