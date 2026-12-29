import dataclasses
import unittest

from repo_ready.d29a_token_bucket_171 import (
    AcquireResult,
    BucketSnapshot,
    MultiKeyTokenBucket,
    TokenBucketPolicy,
    policy_from_mapping,
)


def make(capacity=3, refill_tokens=1, refill_interval_ms=1000, burst=None):
    return MultiKeyTokenBucket(
        TokenBucketPolicy(
            capacity=capacity,
            refill_tokens=refill_tokens,
            refill_interval_ms=refill_interval_ms,
            burst=burst,
        )
    )


class TestPolicy(unittest.TestCase):
    def test_burst_defaults_to_capacity(self) -> None:
        self.assertEqual(TokenBucketPolicy(5, 1, 100).burst, 5)

    def test_explicit_burst_kept(self) -> None:
        self.assertEqual(TokenBucketPolicy(5, 1, 100, burst=2).burst, 2)

    def test_refill_rate_is_exact(self) -> None:
        self.assertEqual(str(TokenBucketPolicy(5, 3, 2000).refill_rate), "3/2000")

    def test_policy_is_frozen(self) -> None:
        policy = TokenBucketPolicy(5, 1, 100)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.capacity = 9  # type: ignore[misc]

    def test_rejects_non_int_capacity(self) -> None:
        for bad in (2.0, "3", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketPolicy(bad, 1, 100)  # type: ignore[arg-type]

    def test_rejects_non_int_refill_tokens(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketPolicy(3, 1.5, 100)  # type: ignore[arg-type]

    def test_rejects_non_int_refill_interval(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketPolicy(3, 1, "100")  # type: ignore[arg-type]

    def test_rejects_non_int_burst(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketPolicy(3, 1, 100, burst=1.0)  # type: ignore[arg-type]

    def test_rejects_zero_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(0, 1, 100)

    def test_rejects_zero_refill_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(3, 0, 100)

    def test_rejects_zero_refill_interval(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(3, 1, 0)

    def test_rejects_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(3, -1, 100)

    def test_rejects_zero_burst(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(3, 1, 100, burst=0)

    def test_rejects_burst_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(3, 1, 100, burst=4)

    def test_accepts_huge_ints_without_overflow(self) -> None:
        big = 10**400
        policy = TokenBucketPolicy(big, 1, big)
        self.assertEqual(policy.capacity, big)

    def test_limiter_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]


class TestPolicyFromMapping(unittest.TestCase):
    def test_happy_path(self) -> None:
        policy = policy_from_mapping({"capacity": 4, "refill_tokens": 2, "refill_interval_ms": 500})
        self.assertEqual(policy, TokenBucketPolicy(4, 2, 500))

    def test_with_burst(self) -> None:
        policy = policy_from_mapping(
            {"capacity": 4, "refill_tokens": 2, "refill_interval_ms": 500, "burst": 1}
        )
        self.assertEqual(policy.burst, 1)

    def test_rejects_non_mapping(self) -> None:
        for bad in ([("capacity", 1)], "capacity", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                policy_from_mapping(bad)

    def test_rejects_unknown_field(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping(
                {"capacity": 1, "refill_tokens": 1, "refill_interval_ms": 1, "rate": 2}
            )

    def test_rejects_missing_field(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping({"capacity": 1, "refill_tokens": 1})

    def test_rejects_non_string_field_name_as_unknown(self) -> None:
        with self.assertRaises(ValueError):
            policy_from_mapping(
                {"capacity": 1, "refill_tokens": 1, "refill_interval_ms": 1, 7: "x"}
            )

    def test_rejects_wrong_value_type(self) -> None:
        with self.assertRaises(TypeError):
            policy_from_mapping({"capacity": [1], "refill_tokens": 1, "refill_interval_ms": 1})


class TestAcquire(unittest.TestCase):
    def test_starts_full_and_drains(self) -> None:
        bucket = make(capacity=2)
        first = bucket.acquire("a", 0)
        second = bucket.acquire("a", 0)
        self.assertEqual(first, AcquireResult("a", True, 1, 1, 0))
        self.assertEqual(second, AcquireResult("a", True, 1, 0, 0))

    def test_denied_when_empty_and_consumes_nothing(self) -> None:
        bucket = make(capacity=1, refill_tokens=1, refill_interval_ms=1000)
        bucket.acquire("a", 0)
        denied = bucket.acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 1000)
        self.assertEqual(denied.remaining, 0)
        self.assertEqual(bucket.acquire("a", 1000).allowed, True)

    def test_keys_are_independent(self) -> None:
        bucket = make(capacity=1)
        self.assertTrue(bucket.acquire("a", 0).allowed)
        self.assertFalse(bucket.acquire("a", 0).allowed)
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_refill_is_linear_and_capped_at_capacity(self) -> None:
        bucket = make(capacity=3, refill_tokens=2, refill_interval_ms=1000)
        for _ in range(3):
            bucket.acquire("a", 0)
        self.assertEqual(bucket.available("a", 500), 1)
        self.assertEqual(bucket.available("a", 1000), 2)
        self.assertEqual(bucket.available("a", 10_000), 3)

    def test_fractional_progress_is_not_lost(self) -> None:
        bucket = make(capacity=5, refill_tokens=1, refill_interval_ms=3)
        for _ in range(5):
            bucket.acquire("a", 0)
        bucket.available("a", 1)
        bucket.available("a", 2)
        self.assertEqual(bucket.available("a", 3), 1)

    def test_burst_ceiling_limits_single_request(self) -> None:
        bucket = make(capacity=10, burst=2)
        self.assertTrue(bucket.acquire("a", 0, cost=2).allowed)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=3)

    def test_cost_larger_than_available_reports_wait(self) -> None:
        bucket = make(capacity=4, refill_tokens=1, refill_interval_ms=100)
        bucket.acquire("a", 0, cost=4)
        result = bucket.acquire("a", 0, cost=3)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after_ms, 300)

    def test_partial_tokens_wait_rounds_up(self) -> None:
        bucket = make(capacity=2, refill_tokens=3, refill_interval_ms=10)
        bucket.acquire("a", 0, cost=2)
        # 1 token needs 10/3 ms, rounded up to 4.
        self.assertEqual(bucket.wait_time_ms("a", 0, cost=1), 4)

    def test_first_seen_time_sets_start_of_refill(self) -> None:
        bucket = make(capacity=1, refill_tokens=1, refill_interval_ms=100)
        bucket.acquire("a", 5000)
        self.assertFalse(bucket.acquire("a", 5050).allowed)
        self.assertTrue(bucket.acquire("a", 5100).allowed)

    def test_same_time_repeats_are_idempotent_for_refill(self) -> None:
        bucket = make(capacity=2, refill_tokens=1, refill_interval_ms=100)
        bucket.acquire("a", 0, cost=2)
        for _ in range(3):
            self.assertEqual(bucket.available("a", 50), 0)

    def test_huge_time_values_do_not_overflow(self) -> None:
        bucket = make(capacity=2, refill_tokens=1, refill_interval_ms=10)
        huge = 10**30
        bucket.acquire("a", 0, cost=2)
        self.assertEqual(bucket.available("a", huge), 2)

    def test_result_is_frozen(self) -> None:
        result = make().acquire("a", 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(make().wait_time_ms("a", 0), 0)

    def test_does_not_consume(self) -> None:
        bucket = make(capacity=1)
        self.assertEqual(bucket.wait_time_ms("a", 0), 0)
        self.assertTrue(bucket.acquire("a", 0).allowed)

    def test_estimate_matches_acquire_retry(self) -> None:
        bucket = make(capacity=3, refill_tokens=2, refill_interval_ms=700)
        bucket.acquire("a", 0, cost=3)
        estimate = bucket.wait_time_ms("a", 100, cost=2)
        denied = bucket.acquire("a", 100, cost=2)
        self.assertEqual(estimate, denied.retry_after_ms)
        self.assertTrue(bucket.acquire("a", 100 + estimate, cost=2).allowed)

    def test_rejects_cost_above_burst(self) -> None:
        with self.assertRaises(ValueError):
            make(capacity=3, burst=2).wait_time_ms("a", 0, cost=3)


class TestTimeAndInputValidation(unittest.TestCase):
    def test_time_moving_backwards_raises(self) -> None:
        bucket = make()
        bucket.acquire("a", 100)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 99)

    def test_backwards_time_is_per_key(self) -> None:
        bucket = make()
        bucket.acquire("a", 100)
        self.assertTrue(bucket.acquire("b", 0).allowed)

    def test_rejects_negative_time(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("a", -1)

    def test_rejects_float_time(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", 1.0)  # type: ignore[arg-type]

    def test_rejects_bool_time(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", True)  # type: ignore[arg-type]

    def test_rejects_none_time(self) -> None:
        with self.assertRaises(TypeError):
            make().available("a", None)  # type: ignore[arg-type]

    def test_rejects_non_str_key(self) -> None:
        for bad in (1, None, ["a"], ("a",), b"a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                make().acquire(bad, 0)  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make().acquire(bad, 0)

    def test_rejects_non_int_cost(self) -> None:
        for bad in (1.0, "1", None, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                make().acquire("a", 0, cost=bad)  # type: ignore[arg-type]

    def test_rejects_zero_and_negative_cost(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make().acquire("a", 0, cost=bad)

    def test_rejects_cost_above_capacity_by_default(self) -> None:
        with self.assertRaises(ValueError):
            make(capacity=2).acquire("a", 0, cost=3)

    def test_invalid_input_does_not_create_bucket(self) -> None:
        bucket = make()
        with self.assertRaises(TypeError):
            bucket.acquire(5, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.acquire("a", -1)
        self.assertEqual(bucket.keys(), ())

    def test_failed_cost_check_does_not_create_bucket(self) -> None:
        bucket = make(capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=3)
        self.assertEqual(bucket.keys(), ())

    def test_huge_int_arguments_raise_clean_errors(self) -> None:
        bucket = make(capacity=2)
        with self.assertRaises(ValueError):
            bucket.acquire("a", 0, cost=10**30)
        self.assertEqual(bucket.keys(), ())


class TestSnapshotAndOrdering(unittest.TestCase):
    def test_empty_limiter(self) -> None:
        bucket = make()
        self.assertEqual(bucket.keys(), ())
        self.assertEqual(bucket.snapshot(0), ())

    def test_keys_are_sorted(self) -> None:
        bucket = make()
        for key in ("zeta", "alpha", "mid"):
            bucket.acquire(key, 0)
        self.assertEqual(bucket.keys(), ("alpha", "mid", "zeta"))

    def test_snapshot_sorted_and_refilled(self) -> None:
        bucket = make(capacity=2, refill_tokens=1, refill_interval_ms=100)
        bucket.acquire("b", 0, cost=2)
        bucket.acquire("a", 0)
        snap = bucket.snapshot(100)
        self.assertEqual(
            snap,
            (
                BucketSnapshot("a", 2, 2, 100),
                BucketSnapshot("b", 1, 2, 100),
            ),
        )

    def test_order_of_insertion_does_not_change_snapshot(self) -> None:
        first = make()
        second = make()
        for key in ("x", "y", "z"):
            first.acquire(key, 0)
        for key in ("z", "y", "x"):
            second.acquire(key, 0)
        self.assertEqual(first.snapshot(0), second.snapshot(0))

    def test_snapshot_rejects_bad_time(self) -> None:
        with self.assertRaises(TypeError):
            make().snapshot(1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            make().snapshot(-5)


class TestDeterminism(unittest.TestCase):
    def test_same_script_same_results(self) -> None:
        script = [("a", 0, 1), ("a", 0, 2), ("b", 50, 1), ("a", 400, 1), ("b", 900, 3)]

        def run():
            bucket = make(capacity=3, refill_tokens=1, refill_interval_ms=200, burst=3)
            return [bucket.acquire(k, t, cost=c) for k, t, c in script]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
