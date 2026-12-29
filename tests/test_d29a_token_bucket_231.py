import unittest

from repo_ready.d29a_token_bucket_231 import (
    BucketSpec,
    Decision,
    TokenBucketLimiter,
    acquire_batch,
)


def make(capacity: int = 3, rate: float = 1.0, **overrides: BucketSpec) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketSpec(capacity, rate), dict(overrides))


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_is_stored(self) -> None:
        spec = BucketSpec(5, 2)
        self.assertEqual((spec.capacity, spec.refill_per_second), (5, 2))

    def test_capacity_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(2.0, 1.0)  # type: ignore[arg-type]

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(True, 1.0)  # type: ignore[arg-type]

    def test_capacity_below_one_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(0, 1.0)

    def test_rate_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(1, "1")  # type: ignore[arg-type]

    def test_rate_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, 0)
        with self.assertRaises(ValueError):
            BucketSpec(1, -0.5)

    def test_rate_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, float("inf"))
        with self.assertRaises(ValueError):
            BucketSpec(1, float("nan"))

    def test_rate_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(1, 10**400)


class TestAcquire(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        limiter = make(capacity=3)
        self.assertEqual(limiter.available("a", 0), 3.0)

    def test_spends_tokens_until_empty(self) -> None:
        limiter = make(capacity=2, rate=1.0)
        first = limiter.acquire("a", 1, 0)
        second = limiter.acquire("a", 1, 0)
        third = limiter.acquire("a", 1, 0)
        self.assertEqual([first.allowed, second.allowed, third.allowed], [True, True, False])
        self.assertEqual(first, Decision("a", True, 1, 1.0, 0.0))

    def test_denied_reports_retry_after(self) -> None:
        limiter = make(capacity=1, rate=2.0)
        limiter.acquire("a", 1, 0)
        denied = limiter.acquire("a", 1, 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 0.5)
        self.assertEqual(denied.tokens_after, 0.0)

    def test_refill_is_elapsed_times_rate(self) -> None:
        limiter = make(capacity=10, rate=2.0)
        limiter.acquire("a", 10, 0)
        self.assertEqual(limiter.available("a", 1.5), 3.0)

    def test_refill_capped_at_capacity_burst_ceiling(self) -> None:
        limiter = make(capacity=4, rate=1.0)
        limiter.acquire("a", 1, 0)
        self.assertEqual(limiter.available("a", 10_000), 4.0)

    def test_fractional_refill_accumulates(self) -> None:
        limiter = make(capacity=5, rate=0.5)
        limiter.acquire("a", 5, 0)
        self.assertFalse(limiter.acquire("a", 1, 1).allowed)
        self.assertTrue(limiter.acquire("a", 1, 2).allowed)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        limiter = make(capacity=3)
        self.assertTrue(limiter.acquire("a", 3, 0).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = make(capacity=1)
        self.assertTrue(limiter.acquire("a", 1, 0).allowed)
        self.assertFalse(limiter.acquire("a", 1, 0).allowed)
        self.assertTrue(limiter.acquire("b", 1, 0).allowed)

    def test_per_key_override_applies(self) -> None:
        limiter = make(capacity=1, vip=BucketSpec(3, 1.0))
        self.assertEqual(limiter.spec_for("vip").capacity, 3)
        self.assertEqual(limiter.spec_for("other").capacity, 1)
        self.assertEqual(limiter.available("vip", 0), 3.0)
        self.assertEqual(limiter.available("other", 0), 1.0)

    def test_integer_and_float_time_agree(self) -> None:
        a = make(capacity=2, rate=1.0)
        b = make(capacity=2, rate=1.0)
        a.acquire("k", 2, 0)
        b.acquire("k", 2, 0.0)
        self.assertEqual(a.available("k", 1), b.available("k", 1.0))

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("a", 0, 0)

    def test_cost_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("a", -1, 0)

    def test_cost_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", 1.0, 0)  # type: ignore[arg-type]

    def test_cost_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", True, 0)  # type: ignore[arg-type]

    def test_cost_above_capacity_rejected_without_creating_bucket(self) -> None:
        limiter = make(capacity=2)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 3, 0)
        self.assertEqual(limiter.keys(), [])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("", 1, 0)

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire(["a"], 1, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            make().acquire(None, 1, 0)  # type: ignore[arg-type]

    def test_now_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", 1, "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            make().acquire("a", 1, None)  # type: ignore[arg-type]

    def test_now_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make().acquire("a", 1, True)  # type: ignore[arg-type]

    def test_now_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("a", 1, float("nan"))
        with self.assertRaises(ValueError):
            make().acquire("a", 1, float("inf"))

    def test_now_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make().acquire("a", 1, 10**400)

    def test_now_moving_backwards_rejected(self) -> None:
        limiter = make()
        limiter.acquire("a", 1, 10)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 1, 9)

    def test_invalid_call_does_not_mutate_state(self) -> None:
        limiter = make(capacity=3)
        limiter.acquire("a", 1, 5)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 1, 4)
        self.assertEqual(limiter.available("a", 5), 2.0)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(make(capacity=2, rate=1.0).wait_time("a", 2, 0), 0.0)

    def test_wait_for_missing_tokens(self) -> None:
        limiter = make(capacity=4, rate=2.0)
        limiter.acquire("a", 4, 0)
        self.assertEqual(limiter.wait_time("a", 3, 0), 1.5)

    def test_wait_shrinks_with_time(self) -> None:
        limiter = make(capacity=4, rate=2.0)
        limiter.acquire("a", 4, 0)
        self.assertEqual(limiter.wait_time("a", 3, 1), 0.5)

    def test_wait_matches_acquire_retry_after(self) -> None:
        limiter = make(capacity=2, rate=0.25)
        limiter.acquire("a", 2, 0)
        expected = limiter.wait_time("a", 2, 0)
        self.assertEqual(limiter.acquire("a", 2, 0).retry_after, expected)

    def test_wait_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make(capacity=2).wait_time("a", 5, 0)

    def test_wait_invalid_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make().wait_time("a", 0, 0)
        with self.assertRaises(TypeError):
            make().wait_time("a", "1", 0)  # type: ignore[arg-type]


class TestLimiterValidation(unittest.TestCase):
    def test_default_must_be_spec(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(default=(1, 1.0))  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), [("a", BucketSpec(1, 1.0))])  # type: ignore[arg-type]

    def test_override_value_must_be_spec(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {"a": (1, 1.0)})  # type: ignore[dict-item]

    def test_override_key_must_be_nonempty_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {1: BucketSpec(1, 1.0)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(BucketSpec(1, 1.0), {"": BucketSpec(1, 1.0)})

    def test_spec_for_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            make().spec_for(3)  # type: ignore[arg-type]

    def test_keys_sorted_and_only_seen_keys(self) -> None:
        limiter = make()
        self.assertEqual(limiter.keys(), [])
        limiter.acquire("zeta", 1, 0)
        limiter.acquire("alpha", 1, 0)
        limiter.available("mid", 0)
        self.assertEqual(limiter.keys(), ["alpha", "mid", "zeta"])


class TestAcquireBatch(unittest.TestCase):
    def test_empty_batch_returns_empty_list(self) -> None:
        self.assertEqual(acquire_batch(make(), []), [])

    def test_decisions_in_input_order_applied_in_time_order(self) -> None:
        limiter = make(capacity=1, rate=1.0)
        requests = [
            {"key": "a", "cost": 1, "now": 2},
            {"key": "a", "cost": 1, "now": 0},
        ]
        decisions = acquire_batch(limiter, requests)
        self.assertEqual([d.allowed for d in decisions], [True, True])
        self.assertEqual([d.key for d in decisions], ["a", "a"])

    def test_same_time_ties_break_by_key_then_index(self) -> None:
        limiter = make(capacity=1, rate=0.001)
        requests = [
            {"key": "b", "cost": 1, "now": 0},
            {"key": "a", "cost": 1, "now": 0},
            {"key": "a", "cost": 1, "now": 0},
        ]
        decisions = acquire_batch(limiter, requests)
        self.assertEqual([(d.key, d.allowed) for d in decisions],
                         [("b", True), ("a", True), ("a", False)])

    def test_batch_is_deterministic(self) -> None:
        requests = [
            {"key": "x", "cost": 2, "now": 1},
            {"key": "y", "cost": 1, "now": 1},
            {"key": "x", "cost": 2, "now": 0},
        ]
        first = acquire_batch(make(capacity=3, rate=1.0), requests)
        second = acquire_batch(make(capacity=3, rate=1.0), requests)
        self.assertEqual(first, second)

    def test_request_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            acquire_batch(make(), [("a", 1, 0)])  # type: ignore[list-item]

    def test_requests_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            acquire_batch(make(), "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            acquire_batch(make(), None)  # type: ignore[arg-type]

    def test_limiter_must_be_limiter(self) -> None:
        with self.assertRaises(TypeError):
            acquire_batch({}, [])  # type: ignore[arg-type]

    def test_missing_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            acquire_batch(make(), [{"key": "a", "cost": 1}])

    def test_extra_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            acquire_batch(make(), [{"key": "a", "cost": 1, "now": 0, "extra": 1}])

    def test_non_str_field_name_rejected_without_crash(self) -> None:
        record = {"key": "a", "cost": 1, "now": 0, 7: "x"}
        with self.assertRaises(ValueError):
            acquire_batch(make(), [record])

    def test_bad_key_in_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            acquire_batch(make(), [{"key": "", "cost": 1, "now": 0}])
        with self.assertRaises(TypeError):
            acquire_batch(make(), [{"key": ["a"], "cost": 1, "now": 0}])

    def test_unhashable_value_in_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            acquire_batch(make(), [{"key": "a", "cost": [1], "now": 0}])

    def test_bad_cost_and_now_in_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            acquire_batch(make(), [{"key": "a", "cost": 0, "now": 0}])
        with self.assertRaises(TypeError):
            acquire_batch(make(), [{"key": "a", "cost": 1, "now": "0"}])
        with self.assertRaises(ValueError):
            acquire_batch(make(), [{"key": "a", "cost": 1, "now": float("nan")}])

    def test_cost_above_capacity_in_batch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            acquire_batch(make(capacity=1), [{"key": "a", "cost": 2, "now": 0}])


if __name__ == "__main__":
    unittest.main()
