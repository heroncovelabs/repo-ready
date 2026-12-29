import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_token_bucket_031 import (
    AcquireResult,
    BucketSpec,
    BucketView,
    TokenBucketLimiter,
)


def limiter(capacity: int = 3, rate: float = 1.0, overrides=None) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketSpec(capacity, rate), overrides)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_is_stored(self) -> None:
        spec = BucketSpec(5, 2.5)
        self.assertEqual((spec.capacity, spec.refill_per_second), (5, 2.5))

    def test_int_rate_is_accepted(self) -> None:
        self.assertEqual(BucketSpec(1, 4).refill_per_second, 4)

    def test_spec_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            BucketSpec(1, 1.0).capacity = 2  # type: ignore[misc]

    def test_capacity_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(2.0, 1.0)  # type: ignore[arg-type]

    def test_capacity_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(True, 1.0)  # type: ignore[arg-type]

    def test_capacity_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(0, 1.0)

    def test_negative_capacity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(-3, 1.0)

    def test_rate_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(1, "1.0")  # type: ignore[arg-type]

    def test_rate_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(1, True)  # type: ignore[arg-type]

    def test_rate_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(1, None)  # type: ignore[arg-type]

    def test_rate_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, 0.0)

    def test_negative_rate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, -0.5)

    def test_nan_rate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, float("nan"))

    def test_infinite_rate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, float("inf"))

    def test_huge_int_rate_does_not_overflow(self) -> None:
        self.assertEqual(BucketSpec(1, 10**400).refill_per_second, 10**400)

    def test_huge_int_capacity_is_accepted(self) -> None:
        self.assertEqual(BucketSpec(10**400, 1.0).capacity, 10**400)


class TestTryAcquire(unittest.TestCase):
    def test_bucket_starts_full(self) -> None:
        result = limiter(capacity=3).try_acquire("a", 0)
        self.assertEqual(result, AcquireResult("a", True, 2.0, 0.0))

    def test_burst_ceiling_then_denial(self) -> None:
        rl = limiter(capacity=2, rate=1.0)
        self.assertTrue(rl.try_acquire("a", 0).allowed)
        self.assertTrue(rl.try_acquire("a", 0).allowed)
        denied = rl.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.0)

    def test_denied_request_does_not_consume(self) -> None:
        rl = limiter(capacity=1, rate=1.0)
        rl.try_acquire("a", 0)
        rl.try_acquire("a", 0)
        rl.try_acquire("a", 0)
        self.assertEqual(rl.snapshot(0)[0].tokens, 0.0)
        self.assertTrue(rl.try_acquire("a", 1.0).allowed)

    def test_refill_restores_tokens(self) -> None:
        rl = limiter(capacity=2, rate=1.0)
        rl.try_acquire("a", 0)
        rl.try_acquire("a", 0)
        result = rl.try_acquire("a", 1.0)
        self.assertTrue(result.allowed)
        self.assertEqual(result.tokens_remaining, 0.0)

    def test_refill_is_fractional(self) -> None:
        rl = limiter(capacity=2, rate=2.0)
        rl.try_acquire("a", 0)
        rl.try_acquire("a", 0)
        self.assertFalse(rl.try_acquire("a", 0.25).allowed)
        self.assertTrue(rl.try_acquire("a", 0.5).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        rl = limiter(capacity=3, rate=10.0)
        rl.try_acquire("a", 0)
        result = rl.try_acquire("a", 1000)
        self.assertEqual(result.tokens_remaining, 2.0)

    def test_cost_consumes_multiple_tokens(self) -> None:
        rl = limiter(capacity=5, rate=1.0)
        result = rl.try_acquire("a", 0, cost=3)
        self.assertEqual((result.allowed, result.tokens_remaining), (True, 2.0))

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        self.assertTrue(limiter(capacity=4).try_acquire("a", 0, cost=4).allowed)

    def test_cost_above_capacity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=4).try_acquire("a", 0, cost=5)

    def test_cost_zero_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", 0, cost=0)

    def test_negative_cost_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", 0, cost=-1)

    def test_float_cost_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("a", 0, cost=1.0)  # type: ignore[arg-type]

    def test_bool_cost_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("a", 0, cost=True)  # type: ignore[arg-type]

    def test_keys_are_independent(self) -> None:
        rl = limiter(capacity=1, rate=1.0)
        self.assertTrue(rl.try_acquire("a", 0).allowed)
        self.assertFalse(rl.try_acquire("a", 0).allowed)
        self.assertTrue(rl.try_acquire("b", 0).allowed)

    def test_per_key_override_applies(self) -> None:
        rl = limiter(capacity=1, rate=1.0, overrides={"vip": BucketSpec(3, 1.0)})
        self.assertEqual(rl.try_acquire("vip", 0).tokens_remaining, 2.0)
        self.assertEqual(rl.try_acquire("std", 0).tokens_remaining, 0.0)

    def test_wait_seconds_reports_time_to_next_token(self) -> None:
        rl = limiter(capacity=1, rate=4.0)
        rl.try_acquire("a", 0)
        result = rl.try_acquire("a", 0)
        self.assertEqual(result.wait_seconds, 0.25)

    def test_wait_seconds_for_larger_cost(self) -> None:
        rl = limiter(capacity=5, rate=2.0)
        rl.try_acquire("a", 0, cost=5)
        self.assertEqual(rl.try_acquire("a", 0, cost=3).wait_seconds, 1.5)

    def test_allowed_result_has_zero_wait(self) -> None:
        self.assertEqual(limiter().try_acquire("a", 0).wait_seconds, 0.0)

    def test_result_is_frozen(self) -> None:
        result = limiter().try_acquire("a", 0)
        with self.assertRaises(FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]

    def test_clock_going_backwards_is_rejected(self) -> None:
        rl = limiter()
        rl.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            rl.try_acquire("b", 5)

    def test_failed_validation_does_not_change_state(self) -> None:
        rl = limiter(capacity=2, rate=1.0)
        rl.try_acquire("a", 0)
        with self.assertRaises(ValueError):
            rl.try_acquire("a", 0, cost=9)
        self.assertEqual(rl.snapshot(0)[0].tokens, 1.0)

    def test_empty_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("", 0)

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire(7, 0)  # type: ignore[arg-type]

    def test_none_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire(None, 0)  # type: ignore[arg-type]

    def test_bool_now_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("a", True)  # type: ignore[arg-type]

    def test_string_now_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().try_acquire("a", "0")  # type: ignore[arg-type]

    def test_nan_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", float("nan"))

    def test_infinite_now_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", float("inf"))

    def test_huge_int_now_does_not_overflow(self) -> None:
        result = limiter(capacity=2).try_acquire("a", 10**400)
        self.assertTrue(result.allowed)

    def test_huge_int_cost_is_rejected_as_over_capacity(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=2).try_acquire("a", 0, cost=10**400)

    def test_wait_beyond_float_range_is_rejected(self) -> None:
        rl = TokenBucketLimiter(BucketSpec(10**400, 5e-324))
        rl.try_acquire("a", 0, cost=10**400)
        with self.assertRaises(ValueError):
            rl.try_acquire("a", 0, cost=10**400)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(limiter().wait_time("a", 0), 0.0)

    def test_estimates_time_for_empty_bucket(self) -> None:
        rl = limiter(capacity=1, rate=2.0)
        rl.try_acquire("a", 0)
        self.assertEqual(rl.wait_time("a", 0), 0.5)

    def test_wait_shrinks_with_time(self) -> None:
        rl = limiter(capacity=1, rate=2.0)
        rl.try_acquire("a", 0)
        self.assertEqual(rl.wait_time("a", 0.25), 0.25)

    def test_wait_time_does_not_consume(self) -> None:
        rl = limiter(capacity=1, rate=1.0)
        rl.try_acquire("a", 0)
        rl.wait_time("a", 0.5)
        self.assertFalse(rl.try_acquire("a", 0.5).allowed)

    def test_wait_time_does_not_advance_clock(self) -> None:
        rl = limiter()
        rl.wait_time("a", 100)
        self.assertTrue(rl.try_acquire("a", 0).allowed)

    def test_wait_time_for_unknown_key_is_zero(self) -> None:
        self.assertEqual(limiter().wait_time("never-seen", 5), 0.0)

    def test_wait_time_uses_cost(self) -> None:
        rl = limiter(capacity=4, rate=1.0)
        rl.try_acquire("a", 0, cost=4)
        self.assertEqual(rl.wait_time("a", 0, cost=3), 3.0)

    def test_wait_time_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=2).wait_time("a", 0, cost=3)

    def test_wait_time_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            limiter().wait_time("", 0)

    def test_wait_time_rejects_backwards_clock(self) -> None:
        rl = limiter()
        rl.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            rl.wait_time("a", 9)


class TestAcquireBatch(unittest.TestCase):
    def test_results_follow_input_order(self) -> None:
        rl = limiter(capacity=1, rate=1.0)
        results = rl.acquire_batch(
            [{"key": "b"}, {"key": "a"}, {"key": "b"}], now=0
        )
        self.assertEqual([r.key for r in results], ["b", "a", "b"])
        self.assertEqual([r.allowed for r in results], [True, True, False])

    def test_default_cost_is_one(self) -> None:
        rl = limiter(capacity=2)
        rl.acquire_batch([{"key": "a"}], now=0)
        self.assertEqual(rl.snapshot(0)[0].tokens, 1.0)

    def test_explicit_cost(self) -> None:
        rl = limiter(capacity=5)
        rl.acquire_batch([{"key": "a", "cost": 4}], now=0)
        self.assertEqual(rl.snapshot(0)[0].tokens, 1.0)

    def test_empty_batch_returns_empty_list(self) -> None:
        self.assertEqual(limiter().acquire_batch([], now=0), [])

    def test_empty_batch_still_validates_now(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch([], now="0")  # type: ignore[arg-type]

    def test_generator_input_is_accepted(self) -> None:
        results = limiter().acquire_batch(({"key": k} for k in "xy"), now=0)
        self.assertEqual(len(results), 2)

    def test_malformed_record_leaves_state_untouched(self) -> None:
        rl = limiter(capacity=5)
        with self.assertRaises(ValueError):
            rl.acquire_batch([{"key": "a"}, {"cost": 1}], now=0)
        self.assertEqual(rl.snapshot(0), [])

    def test_non_mapping_record_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch(["a"], now=0)  # type: ignore[list-item]

    def test_list_record_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch([["a", 1]], now=0)  # type: ignore[list-item]

    def test_unknown_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire_batch([{"key": "a", "weight": 2}], now=0)

    def test_missing_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire_batch([{"cost": 1}], now=0)

    def test_unhashable_key_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch([{"key": ["a"]}], now=0)

    def test_empty_key_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire_batch([{"key": ""}], now=0)

    def test_list_cost_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch([{"key": "a", "cost": [1]}], now=0)

    def test_none_cost_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch([{"key": "a", "cost": None}], now=0)

    def test_cost_over_capacity_in_batch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=2).acquire_batch([{"key": "a", "cost": 3}], now=0)

    def test_string_requests_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch("abc", now=0)  # type: ignore[arg-type]

    def test_mapping_requests_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch({"key": "a"}, now=0)  # type: ignore[arg-type]

    def test_non_iterable_requests_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire_batch(5, now=0)  # type: ignore[arg-type]


class TestSnapshot(unittest.TestCase):
    def test_empty_limiter_has_no_views(self) -> None:
        self.assertEqual(limiter().snapshot(0), [])

    def test_sorted_by_key(self) -> None:
        rl = limiter()
        rl.try_acquire("zeta", 0)
        rl.try_acquire("alpha", 0)
        rl.try_acquire("mid", 0)
        self.assertEqual(
            [v.key for v in rl.snapshot(0)], ["alpha", "mid", "zeta"]
        )

    def test_view_fields(self) -> None:
        rl = limiter(capacity=4, rate=2.0)
        rl.try_acquire("a", 0)
        self.assertEqual(
            rl.snapshot(0),
            [BucketView("a", 4, 2.0, 3.0)],
        )

    def test_snapshot_projects_refill_without_mutating(self) -> None:
        rl = limiter(capacity=4, rate=2.0)
        rl.try_acquire("a", 0, cost=4)
        self.assertEqual(rl.snapshot(1.0)[0].tokens, 2.0)
        self.assertEqual(rl.snapshot(0)[0].tokens, 0.0)

    def test_snapshot_rejects_backwards_clock(self) -> None:
        rl = limiter()
        rl.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            rl.snapshot(4)

    def test_snapshot_rejects_bad_now(self) -> None:
        with self.assertRaises(TypeError):
            limiter().snapshot(None)  # type: ignore[arg-type]


class TestConstructor(unittest.TestCase):
    def test_default_must_be_spec(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter((1, 1.0))  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), [("a", BucketSpec(1, 1.0))])  # type: ignore[arg-type]

    def test_override_value_must_be_spec(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {"a": (1, 1.0)})  # type: ignore[dict-item]

    def test_override_key_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {"": BucketSpec(1, 1.0)})

    def test_override_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {3: BucketSpec(1, 1.0)})  # type: ignore[dict-item]

    def test_none_overrides_means_none(self) -> None:
        self.assertTrue(TokenBucketLimiter(BucketSpec(1, 1.0), None).try_acquire("a", 0).allowed)


if __name__ == "__main__":
    unittest.main()
