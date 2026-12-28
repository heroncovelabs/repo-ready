import math
import unittest

from repo_ready.d28f_token_bucket_061 import (
    AcquireResult,
    BucketState,
    MultiKeyTokenBucket,
    RateLimit,
    process_records,
)

BIG = 10**400  # too large for float()


def make_bucket(capacity: int = 3, rate: float = 1.0) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(RateLimit(capacity, rate))


class TestRateLimit(unittest.TestCase):
    def test_valid_limit_fields(self) -> None:
        limit = RateLimit(5, 2)
        self.assertEqual(limit.capacity, 5)
        self.assertEqual(limit.refill_per_second, 2)

    def test_rejects_capacity_below_one(self) -> None:
        with self.assertRaises(ValueError):
            RateLimit(0, 1.0)

    def test_rejects_negative_capacity(self) -> None:
        with self.assertRaises(ValueError):
            RateLimit(-4, 1.0)

    def test_rejects_non_int_capacity(self) -> None:
        for value in (2.0, "2", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RateLimit(value, 1.0)

    def test_rejects_zero_refill(self) -> None:
        with self.assertRaises(ValueError):
            RateLimit(1, 0)

    def test_rejects_negative_refill(self) -> None:
        with self.assertRaises(ValueError):
            RateLimit(1, -0.5)

    def test_rejects_non_finite_refill(self) -> None:
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RateLimit(1, value)

    def test_rejects_refill_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            RateLimit(1, BIG)

    def test_rejects_bool_and_str_refill(self) -> None:
        for value in (True, "1", None, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    RateLimit(1, value)


class TestConstruction(unittest.TestCase):
    def test_rejects_non_limit_default(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket((3, 1.0))

    def test_new_key_starts_full(self) -> None:
        bucket = make_bucket(capacity=4)
        self.assertEqual(bucket.available("a", 0), 4.0)

    def test_keys_empty_initially(self) -> None:
        self.assertEqual(make_bucket().keys(), [])
        self.assertIsNone(make_bucket().state("a"))


class TestKeyValidation(unittest.TestCase):
    def test_rejects_non_str_key_on_every_method(self) -> None:
        bucket = make_bucket()
        for bad in (None, 1, b"a", ["a"], ("a",)):
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    bucket.try_acquire(bad, 0)
                with self.assertRaises(TypeError):
                    bucket.available(bad, 0)
                with self.assertRaises(TypeError):
                    bucket.wait_time(bad, 0)
                with self.assertRaises(TypeError):
                    bucket.state(bad)
                with self.assertRaises(TypeError):
                    bucket.limit_for(bad)

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().try_acquire("", 0)

    def test_set_limit_rejects_bad_key(self) -> None:
        with self.assertRaises(TypeError):
            make_bucket().set_limit(5, RateLimit(1, 1.0))
        with self.assertRaises(ValueError):
            make_bucket().set_limit("", RateLimit(1, 1.0))


class TestTimeValidation(unittest.TestCase):
    def test_rejects_wrong_time_types(self) -> None:
        bucket = make_bucket()
        for bad in (None, "1", True, [0], b"0"):
            with self.subTest(now=bad):
                with self.assertRaises(TypeError):
                    bucket.try_acquire("a", bad)

    def test_rejects_non_finite_time(self) -> None:
        bucket = make_bucket()
        for bad in (math.inf, -math.inf, math.nan):
            with self.subTest(now=bad):
                with self.assertRaises(ValueError):
                    bucket.try_acquire("a", bad)

    def test_rejects_negative_time(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().try_acquire("a", -1)

    def test_rejects_time_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().try_acquire("a", BIG)

    def test_accepts_int_time(self) -> None:
        result = make_bucket().try_acquire("a", 0)
        self.assertTrue(result.allowed)

    def test_time_going_backwards_is_rejected(self) -> None:
        bucket = make_bucket()
        bucket.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 4.9)
        with self.assertRaises(ValueError):
            bucket.available("a", 4)
        with self.assertRaises(ValueError):
            bucket.wait_time("a", 4)

    def test_time_going_backwards_does_not_affect_other_keys(self) -> None:
        bucket = make_bucket()
        bucket.try_acquire("a", 5)
        self.assertTrue(bucket.try_acquire("b", 1).allowed)


class TestCostValidation(unittest.TestCase):
    def test_rejects_non_int_cost(self) -> None:
        bucket = make_bucket()
        for bad in (1.0, "1", None, True, [1]):
            with self.subTest(cost=bad):
                with self.assertRaises(TypeError):
                    bucket.try_acquire("a", 0, bad)

    def test_rejects_zero_and_negative_cost(self) -> None:
        bucket = make_bucket()
        for bad in (0, -1):
            with self.subTest(cost=bad):
                with self.assertRaises(ValueError):
                    bucket.try_acquire("a", 0, bad)

    def test_rejects_cost_above_burst_ceiling(self) -> None:
        bucket = make_bucket(capacity=3)
        with self.assertRaises(ValueError):
            bucket.try_acquire("a", 0, 4)
        with self.assertRaises(ValueError):
            bucket.wait_time("a", 0, 4)

    def test_cost_equal_to_ceiling_is_allowed(self) -> None:
        self.assertTrue(make_bucket(capacity=3).try_acquire("a", 0, 3).allowed)

    def test_huge_cost_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            make_bucket().try_acquire("a", 0, BIG)


class TestAcquire(unittest.TestCase):
    def test_burst_up_to_capacity_then_denied(self) -> None:
        bucket = make_bucket(capacity=3, rate=1.0)
        allowed = [bucket.try_acquire("a", 0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_allowed_result_fields(self) -> None:
        result = make_bucket(capacity=3).try_acquire("a", 0, 2)
        self.assertEqual(result, AcquireResult("a", True, 2, 1.0, 0.0))

    def test_denied_result_fields_and_no_consumption(self) -> None:
        bucket = make_bucket(capacity=2, rate=2.0)
        bucket.try_acquire("a", 0, 2)
        denied = bucket.try_acquire("a", 0, 1)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.0)
        self.assertEqual(denied.retry_after, 0.5)
        self.assertEqual(bucket.available("a", 0), 0.0)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        bucket = make_bucket(capacity=2, rate=1.0)
        bucket.try_acquire("a", 0, 1)
        self.assertFalse(bucket.try_acquire("a", 0, 2).allowed)
        self.assertEqual(bucket.available("a", 0), 1.0)
        self.assertTrue(bucket.try_acquire("a", 0, 1).allowed)

    def test_result_is_frozen(self) -> None:
        result = make_bucket().try_acquire("a", 0)
        with self.assertRaises(AttributeError):
            result.allowed = False  # type: ignore[misc]


class TestRefillMath(unittest.TestCase):
    def test_partial_refill(self) -> None:
        bucket = make_bucket(capacity=10, rate=2.0)
        bucket.try_acquire("a", 0, 10)
        self.assertEqual(bucket.available("a", 1.5), 3.0)

    def test_refill_capped_at_burst_ceiling(self) -> None:
        bucket = make_bucket(capacity=3, rate=1.0)
        bucket.try_acquire("a", 0, 1)
        self.assertEqual(bucket.available("a", 1000), 3.0)

    def test_fractional_refill_accumulates(self) -> None:
        bucket = make_bucket(capacity=2, rate=0.5)
        bucket.try_acquire("a", 0, 2)
        self.assertFalse(bucket.try_acquire("a", 1, 1).allowed)
        self.assertTrue(bucket.try_acquire("a", 2, 1).allowed)

    def test_state_updated_on_acquire(self) -> None:
        bucket = make_bucket(capacity=3, rate=1.0)
        bucket.try_acquire("a", 4, 1)
        self.assertEqual(bucket.state("a"), BucketState(2.0, 4.0))

    def test_available_does_not_mutate_state(self) -> None:
        bucket = make_bucket(capacity=3, rate=1.0)
        bucket.try_acquire("a", 0, 3)
        before = bucket.state("a")
        bucket.available("a", 2)
        self.assertEqual(bucket.state("a"), before)

    def test_keys_are_independent(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        self.assertTrue(bucket.try_acquire("a", 0).allowed)
        self.assertFalse(bucket.try_acquire("a", 0).allowed)
        self.assertTrue(bucket.try_acquire("b", 0).allowed)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(make_bucket().wait_time("a", 0), 0.0)

    def test_matches_retry_after_on_denial(self) -> None:
        bucket = make_bucket(capacity=2, rate=4.0)
        bucket.try_acquire("a", 0, 2)
        denied = bucket.try_acquire("a", 0, 2)
        self.assertEqual(bucket.wait_time("a", 0, 2), denied.retry_after)
        self.assertEqual(denied.retry_after, 0.5)

    def test_wait_time_is_zero_after_waiting(self) -> None:
        bucket = make_bucket(capacity=2, rate=4.0)
        bucket.try_acquire("a", 0, 2)
        wait = bucket.wait_time("a", 0, 2)
        self.assertTrue(bucket.try_acquire("a", wait, 2).allowed)

    def test_wait_time_does_not_mutate(self) -> None:
        bucket = make_bucket(capacity=2, rate=1.0)
        bucket.try_acquire("a", 0, 2)
        bucket.wait_time("a", 1, 2)
        self.assertEqual(bucket.state("a"), BucketState(0.0, 0.0))


class TestOverridesAndKeys(unittest.TestCase):
    def test_override_applies_to_key_only(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        bucket.set_limit("vip", RateLimit(5, 1.0))
        self.assertEqual(bucket.limit_for("vip").capacity, 5)
        self.assertEqual(bucket.limit_for("other").capacity, 1)
        self.assertEqual(bucket.available("vip", 0), 5.0)
        self.assertEqual(bucket.available("other", 0), 1.0)

    def test_set_limit_rejects_non_limit(self) -> None:
        with self.assertRaises(TypeError):
            make_bucket().set_limit("a", (1, 1.0))

    def test_lowering_ceiling_clamps_stored_tokens(self) -> None:
        bucket = make_bucket(capacity=10, rate=1.0)
        bucket.try_acquire("a", 0, 1)
        bucket.set_limit("a", RateLimit(4, 1.0))
        self.assertEqual(bucket.available("a", 0), 4.0)

    def test_keys_sorted(self) -> None:
        bucket = make_bucket()
        for key in ("zeta", "alpha", "mid"):
            bucket.try_acquire(key, 0)
        self.assertEqual(bucket.keys(), ["alpha", "mid", "zeta"])


class TestProcessRecords(unittest.TestCase):
    def test_results_follow_input_order(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        records = [("a", 0, 1), ("b", 0, 1), ("a", 0, 1)]
        results = process_records(bucket, records)
        self.assertEqual([r.key for r in results], ["a", "b", "a"])
        self.assertEqual([r.allowed for r in results], [True, True, False])

    def test_applies_in_time_order_with_stable_ties(self) -> None:
        bucket = make_bucket(capacity=1, rate=0.5)
        records = [("a", 2, 1), ("a", 1, 1)]
        results = process_records(bucket, records)
        # Applied as t=1 then t=2: t=1 spends the token, t=2 has only 0.5.
        self.assertEqual([r.allowed for r in results], [False, True])
        self.assertEqual(bucket.state("a"), BucketState(0.5, 2.0))

    def test_equal_times_keep_input_order(self) -> None:
        bucket = make_bucket(capacity=1, rate=1.0)
        results = process_records(bucket, [("a", 0, 1), ("a", 0, 1)])
        self.assertEqual([r.allowed for r in results], [True, False])

    def test_empty_records_return_empty_list(self) -> None:
        self.assertEqual(process_records(make_bucket(), []), [])

    def test_rejects_non_bucket(self) -> None:
        with self.assertRaises(TypeError):
            process_records(object(), [])

    def test_rejects_string_and_none_records(self) -> None:
        for bad in ("abc", None, 5):
            with self.subTest(records=bad):
                with self.assertRaises(TypeError):
                    process_records(make_bucket(), bad)

    def test_rejects_malformed_record_shape(self) -> None:
        for bad in ([("a", 0)], [["a", 0, 1]], ["a"], [("a", 0, 1, 2)], [None]):
            with self.subTest(records=bad):
                with self.assertRaises(TypeError):
                    process_records(make_bucket(), bad)

    def test_rejects_bad_record_values(self) -> None:
        cases = [
            ([(5, 0, 1)], TypeError),
            ([("", 0, 1)], ValueError),
            ([("a", "0", 1)], TypeError),
            ([("a", -1, 1)], ValueError),
            ([("a", 0, 0)], ValueError),
            ([("a", 0, 1.0)], TypeError),
            ([("a", 0, 99)], ValueError),
            ([("a", math.nan, 1)], ValueError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                with self.assertRaises(error):
                    process_records(make_bucket(capacity=3), records)

    def test_bad_record_leaves_bucket_unchanged(self) -> None:
        bucket = make_bucket(capacity=3)
        bucket.try_acquire("a", 0, 1)
        before = bucket.state("a")
        with self.assertRaises(ValueError):
            process_records(bucket, [("a", 1, 1), ("b", 1, 99)])
        self.assertEqual(bucket.state("a"), before)
        self.assertIsNone(bucket.state("b"))

    def test_backwards_time_leaves_bucket_unchanged(self) -> None:
        bucket = make_bucket(capacity=3)
        bucket.try_acquire("a", 5, 1)
        before = bucket.state("a")
        with self.assertRaises(ValueError):
            process_records(bucket, [("b", 1, 1), ("a", 4, 1)])
        self.assertEqual(bucket.state("a"), before)
        self.assertIsNone(bucket.state("b"))


if __name__ == "__main__":
    unittest.main()
