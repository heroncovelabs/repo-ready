import dataclasses
import unittest

from repo_ready.d30b_token_bucket_151 import (
    MAX_CAPACITY,
    AcquireResult,
    MultiKeyTokenBucket,
    TokenBucketConfig,
)


def bucket(capacity: int = 3, rate: float = 1.0) -> MultiKeyTokenBucket:
    return MultiKeyTokenBucket(TokenBucketConfig(capacity=capacity, refill_rate=rate))


class TestConfig(unittest.TestCase):
    def test_stores_capacity_and_float_rate(self) -> None:
        cfg = TokenBucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(cfg.capacity, 5)
        self.assertIsInstance(cfg.refill_rate, float)
        self.assertEqual(cfg.refill_rate, 2.0)

    def test_is_frozen(self) -> None:
        cfg = TokenBucketConfig(capacity=1, refill_rate=1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 2  # type: ignore[misc]

    def test_capacity_boundaries(self) -> None:
        self.assertEqual(TokenBucketConfig(1, 1.0).capacity, 1)
        self.assertEqual(TokenBucketConfig(MAX_CAPACITY, 1.0).capacity, MAX_CAPACITY)

    def test_capacity_below_one_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=0, refill_rate=1.0)

    def test_capacity_above_max_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=MAX_CAPACITY + 1, refill_rate=1.0)

    def test_capacity_bool_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=True, refill_rate=1.0)

    def test_capacity_float_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=2.0, refill_rate=1.0)  # type: ignore[arg-type]

    def test_rate_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=0)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=-0.5)

    def test_rate_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=float("inf"))
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=float("nan"))

    def test_rate_too_large_int_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=10**400)

    def test_rate_bool_and_str_are_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_rate=True)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_rate="1")  # type: ignore[arg-type]


class TestTryAcquire(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        b = bucket(capacity=3)
        self.assertEqual(b.available("k", 0), 3.0)

    def test_burst_up_to_capacity_then_denied(self) -> None:
        b = bucket(capacity=3, rate=1.0)
        results = [b.try_acquire("k", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.tokens_remaining for r in results], [2.0, 1.0, 0.0, 0.0])

    def test_denied_request_consumes_nothing(self) -> None:
        b = bucket(capacity=1, rate=1.0)
        self.assertTrue(b.try_acquire("k", 0).allowed)
        denied = b.try_acquire("k", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.0)
        self.assertEqual(b.available("k", 0), 0.0)

    def test_denied_reports_wait_seconds(self) -> None:
        b = bucket(capacity=2, rate=4.0)
        b.try_acquire("k", 0, cost=2)
        denied = b.try_acquire("k", 0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_seconds, 0.25)

    def test_allowed_wait_is_zero(self) -> None:
        result = bucket().try_acquire("k", 0)
        self.assertEqual(result.wait_seconds, 0.0)

    def test_refill_is_linear_and_capped_at_capacity(self) -> None:
        b = bucket(capacity=3, rate=2.0)
        b.try_acquire("k", 0, cost=3)
        self.assertEqual(b.available("k", 0.5), 1.0)
        self.assertEqual(b.available("k", 1.0), 2.0)
        self.assertEqual(b.available("k", 100.0), 3.0)

    def test_partial_refill_then_allowed(self) -> None:
        b = bucket(capacity=2, rate=1.0)
        b.try_acquire("k", 0, cost=2)
        self.assertFalse(b.try_acquire("k", 0.5).allowed)
        result = b.try_acquire("k", 1.0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.tokens_remaining, 0.0)

    def test_cost_equal_to_capacity_allowed_when_full(self) -> None:
        b = bucket(capacity=4)
        result = b.try_acquire("k", 0, cost=4)
        self.assertTrue(result.allowed)
        self.assertEqual(result.tokens_remaining, 0.0)

    def test_cost_above_capacity_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket(capacity=2).try_acquire("k", 0, cost=3)

    def test_cost_zero_or_negative_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("k", 0, cost=0)
        with self.assertRaises(ValueError):
            bucket().try_acquire("k", 0, cost=-1)

    def test_cost_bool_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire("k", 0, cost=True)

    def test_cost_float_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire("k", 0, cost=1.0)  # type: ignore[arg-type]

    def test_returns_acquire_result(self) -> None:
        result = bucket().try_acquire("k", 0)
        self.assertIsInstance(result, AcquireResult)
        self.assertEqual(result.key, "k")


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        b = bucket(capacity=1, rate=1.0)
        self.assertTrue(b.try_acquire("a", 0).allowed)
        self.assertFalse(b.try_acquire("a", 0).allowed)
        self.assertTrue(b.try_acquire("b", 0).allowed)

    def test_keys_sorted_and_only_seen_keys(self) -> None:
        b = bucket()
        self.assertEqual(b.keys(), [])
        b.try_acquire("zeta", 0)
        b.try_acquire("alpha", 0)
        b.available("never-used", 0)
        self.assertEqual(b.keys(), ["alpha", "zeta"])

    def test_empty_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("", 0)

    def test_non_str_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire(7, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket().try_acquire(["a"], 0)  # type: ignore[arg-type]

    def test_time_going_backwards_for_key_is_value_error(self) -> None:
        b = bucket()
        b.try_acquire("k", 5)
        with self.assertRaises(ValueError):
            b.try_acquire("k", 4)

    def test_same_time_twice_is_allowed(self) -> None:
        b = bucket(capacity=2)
        b.try_acquire("k", 1)
        self.assertTrue(b.try_acquire("k", 1).allowed)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(bucket(capacity=2).wait_time("k", 0, cost=2), 0.0)

    def test_estimates_time_for_missing_tokens(self) -> None:
        b = bucket(capacity=4, rate=2.0)
        b.try_acquire("k", 0, cost=4)
        self.assertEqual(b.wait_time("k", 0, cost=3), 1.5)
        self.assertEqual(b.wait_time("k", 1.0, cost=3), 0.5)

    def test_wait_time_does_not_consume(self) -> None:
        b = bucket(capacity=1, rate=1.0)
        b.try_acquire("k", 0)
        self.assertEqual(b.wait_time("k", 0.5), 0.5)
        self.assertEqual(b.available("k", 0.5), 0.5)

    def test_wait_time_matches_acquire_boundary(self) -> None:
        b = bucket(capacity=1, rate=4.0)
        b.try_acquire("k", 0)
        wait = b.wait_time("k", 0)
        self.assertFalse(b.try_acquire("k", wait - 1e-9).allowed)
        self.assertTrue(b.try_acquire("k", wait).allowed)

    def test_wait_time_cost_above_capacity_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket(capacity=2).wait_time("k", 0, cost=3)

    def test_wait_time_negative_now_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().wait_time("k", -1)


class TestTimeValidation(unittest.TestCase):
    def test_negative_now_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("k", -0.1)

    def test_nan_and_inf_now_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("k", float("nan"))
        with self.assertRaises(ValueError):
            bucket().available("k", float("inf"))

    def test_huge_int_now_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            bucket().try_acquire("k", 10**400)

    def test_now_bool_and_str_are_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            bucket().try_acquire("k", True)
        with self.assertRaises(TypeError):
            bucket().available("k", "0")  # type: ignore[arg-type]

    def test_zero_now_is_valid(self) -> None:
        self.assertTrue(bucket().try_acquire("k", 0).allowed)


class TestConstructorValidation(unittest.TestCase):
    def test_config_must_be_token_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1, "refill_rate": 1.0})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(None)  # type: ignore[arg-type]


class TestAcquireBatch(unittest.TestCase):
    def test_empty_iterable_returns_empty_list(self) -> None:
        b = bucket()
        self.assertEqual(b.acquire_batch([]), [])
        self.assertEqual(b.keys(), [])

    def test_results_in_input_order(self) -> None:
        b = bucket(capacity=1, rate=1.0)
        results = b.acquire_batch(
            [
                {"key": "b", "now": 0},
                {"key": "a", "now": 0},
                {"key": "b", "now": 0},
                {"key": "a", "now": 0.5},
            ]
        )
        self.assertEqual([r.key for r in results], ["b", "a", "b", "a"])
        self.assertEqual([r.allowed for r in results], [True, True, False, False])

    def test_cost_defaults_to_one_and_is_honoured(self) -> None:
        b = bucket(capacity=3)
        results = b.acquire_batch([{"key": "k", "now": 0}, {"key": "k", "now": 0, "cost": 2}])
        self.assertEqual([r.tokens_remaining for r in results], [2.0, 0.0])

    def test_malformed_record_applies_nothing(self) -> None:
        b = bucket(capacity=1)
        with self.assertRaises(ValueError):
            b.acquire_batch([{"key": "k", "now": 0}, {"key": "k", "now": -1}])
        self.assertEqual(b.keys(), [])
        self.assertEqual(b.available("k", 0), 1.0)

    def test_record_must_be_mapping(self) -> None:
        for bad in (["k", 0], "k", None, 5):
            with self.subTest(record=bad):
                with self.assertRaises(TypeError):
                    bucket().acquire_batch([bad])  # type: ignore[list-item]

    def test_record_missing_field_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().acquire_batch([{"key": "k"}])
        with self.assertRaises(ValueError):
            bucket().acquire_batch([{"now": 0}])

    def test_record_unknown_field_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bucket().acquire_batch([{"key": "k", "now": 0, "extra": 1}])

    def test_record_bad_key_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bucket().acquire_batch([{"key": ["k"], "now": 0}])

    def test_record_bad_cost_is_checked(self) -> None:
        with self.assertRaises(TypeError):
            bucket().acquire_batch([{"key": "k", "now": 0, "cost": "1"}])
        with self.assertRaises(ValueError):
            bucket(capacity=1).acquire_batch([{"key": "k", "now": 0, "cost": 2}])

    def test_backwards_time_in_batch_applies_nothing(self) -> None:
        b = bucket(capacity=2)
        b.try_acquire("k", 0)
        with self.assertRaises(ValueError):
            b.acquire_batch([{"key": "k", "now": 1}, {"key": "k", "now": 0.5}])
        self.assertEqual(b.available("k", 1), 2.0)

    def test_records_must_be_iterable_not_text_or_mapping(self) -> None:
        for bad in ("abc", b"ab", {"key": "k", "now": 0}, 5, None):
            with self.subTest(records=bad):
                with self.assertRaises(TypeError):
                    bucket().acquire_batch(bad)  # type: ignore[arg-type]

    def test_batch_matches_sequential_try_acquire(self) -> None:
        records = [
            {"key": "a", "now": 0},
            {"key": "a", "now": 0},
            {"key": "b", "now": 1, "cost": 2},
            {"key": "a", "now": 2},
        ]
        batched = bucket(capacity=2, rate=0.5).acquire_batch(records)
        seq = bucket(capacity=2, rate=0.5)
        expected = [seq.try_acquire(r["key"], r["now"], r.get("cost", 1)) for r in records]
        self.assertEqual(batched, expected)


class TestDeterminism(unittest.TestCase):
    def test_same_inputs_same_outputs(self) -> None:
        def run() -> list[AcquireResult]:
            b = bucket(capacity=2, rate=0.3)
            return [b.try_acquire("k", t / 10) for t in range(30)]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
