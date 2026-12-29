import dataclasses
import unittest

from repo_ready.d29a_token_bucket_051 import (
    AcquireResult,
    BucketSpec,
    BucketState,
    MultiKeyTokenBucket,
    refill,
    try_acquire,
    wait_time,
)

SPEC = BucketSpec(rate_per_second=2.0, burst=4)


def full(now: float = 0.0) -> BucketState:
    return BucketState(tokens=float(SPEC.burst), updated_at=now)


class TestBucketSpec(unittest.TestCase):
    def test_stores_values(self) -> None:
        spec = BucketSpec(rate_per_second=0.5, burst=3)
        self.assertEqual(spec.rate_per_second, 0.5)
        self.assertEqual(spec.burst, 3)

    def test_int_rate_is_normalised_to_float(self) -> None:
        self.assertIsInstance(BucketSpec(rate_per_second=5, burst=1).rate_per_second, float)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SPEC.burst = 9  # type: ignore[misc]

    def test_rejects_bool_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(rate_per_second=True, burst=1)

    def test_rejects_string_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(rate_per_second="1", burst=1)  # type: ignore[arg-type]

    def test_rejects_zero_and_negative_rate(self) -> None:
        for rate in (0, 0.0, -1, -0.1):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                BucketSpec(rate_per_second=rate, burst=1)

    def test_rejects_nan_and_infinite_rate(self) -> None:
        for rate in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                BucketSpec(rate_per_second=rate, burst=1)

    def test_rejects_huge_int_rate_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(rate_per_second=10**400, burst=1)

    def test_rejects_bad_burst_type(self) -> None:
        for burst in (2.0, "2", None, True, [2]):
            with self.subTest(burst=burst), self.assertRaises(TypeError):
                BucketSpec(rate_per_second=1, burst=burst)  # type: ignore[arg-type]

    def test_rejects_zero_and_negative_burst(self) -> None:
        for burst in (0, -3):
            with self.subTest(burst=burst), self.assertRaises(ValueError):
                BucketSpec(rate_per_second=1, burst=burst)

    def test_rejects_huge_burst_type_without_overflow(self) -> None:
        self.assertEqual(BucketSpec(rate_per_second=1, burst=10**400).burst, 10**400)


class TestBucketState(unittest.TestCase):
    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-0.1, updated_at=0)

    def test_rejects_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=float("nan"), updated_at=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=float("inf"))

    def test_rejects_bool_and_str(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=True, updated_at=0)
        with self.assertRaises(TypeError):
            BucketState(tokens=1, updated_at="0")  # type: ignore[arg-type]

    def test_rejects_huge_int_timestamp_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=1, updated_at=10**400)


class TestRefill(unittest.TestCase):
    def test_adds_rate_times_elapsed(self) -> None:
        state = refill(BucketState(tokens=0.0, updated_at=10.0), SPEC, 10.5)
        self.assertEqual(state.tokens, 1.0)
        self.assertEqual(state.updated_at, 10.5)

    def test_caps_at_burst(self) -> None:
        state = refill(BucketState(tokens=3.0, updated_at=0.0), SPEC, 100.0)
        self.assertEqual(state.tokens, float(SPEC.burst))

    def test_same_time_changes_nothing(self) -> None:
        state = refill(BucketState(tokens=1.5, updated_at=5.0), SPEC, 5.0)
        self.assertEqual(state.tokens, 1.5)

    def test_fractional_refill_is_exact_for_binary_rates(self) -> None:
        spec = BucketSpec(rate_per_second=0.25, burst=10)
        state = refill(BucketState(tokens=0.0, updated_at=0.0), spec, 2.0)
        self.assertEqual(state.tokens, 0.5)

    def test_time_going_backwards_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1.0, updated_at=10.0), SPEC, 9.0)

    def test_rejects_wrong_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            refill({"tokens": 1}, SPEC, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(full(), {"rate": 1}, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(full(), SPEC, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(full(), SPEC, False)

    def test_rejects_huge_now_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            refill(full(), SPEC, 10**400)


class TestTryAcquire(unittest.TestCase):
    def test_allows_and_consumes(self) -> None:
        result = try_acquire(full(), SPEC, 0.0)
        self.assertEqual(result, AcquireResult(allowed=True, state=BucketState(3.0, 0.0), retry_after=0.0))

    def test_burst_ceiling_then_denial(self) -> None:
        state = full()
        outcomes = []
        for _ in range(5):
            result = try_acquire(state, SPEC, 0.0)
            outcomes.append(result.allowed)
            state = result.state
        self.assertEqual(outcomes, [True, True, True, True, False])

    def test_denial_reports_retry_after_and_keeps_tokens(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        result = try_acquire(state, SPEC, 0.0)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after, 0.5)
        self.assertEqual(result.state.tokens, 0.0)

    def test_denial_still_refills_to_now(self) -> None:
        result = try_acquire(BucketState(tokens=0.0, updated_at=0.0), SPEC, 0.25)
        self.assertFalse(result.allowed)
        self.assertEqual(result.state.updated_at, 0.25)
        self.assertEqual(result.state.tokens, 0.5)
        self.assertEqual(result.retry_after, 0.25)

    def test_multi_token_cost(self) -> None:
        result = try_acquire(full(), SPEC, 0.0, cost=4)
        self.assertTrue(result.allowed)
        self.assertEqual(result.state.tokens, 0.0)

    def test_cost_larger_than_burst_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            try_acquire(full(), SPEC, 0.0, cost=5)

    def test_cost_validation(self) -> None:
        for cost in (0, -1):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                try_acquire(full(), SPEC, 0.0, cost=cost)
        for cost in (1.0, True, "1", None):
            with self.subTest(cost=cost), self.assertRaises(TypeError):
                try_acquire(full(), SPEC, 0.0, cost=cost)  # type: ignore[arg-type]

    def test_rejects_wrong_state_and_spec_types(self) -> None:
        with self.assertRaises(TypeError):
            try_acquire((1.0, 0.0), SPEC, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            try_acquire(full(), (2.0, 4), 0.0)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(wait_time(full(), SPEC, 0.0), 0.0)

    def test_estimates_missing_tokens_over_rate(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        self.assertEqual(wait_time(state, SPEC, 0.0), 0.5)
        self.assertEqual(wait_time(state, SPEC, 0.0, cost=4), 2.0)

    def test_accounts_for_refill_until_now(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        self.assertEqual(wait_time(state, SPEC, 0.25), 0.25)

    def test_wait_matches_acquire_retry_after(self) -> None:
        state = BucketState(tokens=0.5, updated_at=0.0)
        self.assertEqual(
            wait_time(state, SPEC, 0.0, cost=2),
            try_acquire(state, SPEC, 0.0, cost=2).retry_after,
        )

    def test_waiting_the_estimate_makes_acquire_succeed(self) -> None:
        state = BucketState(tokens=0.0, updated_at=0.0)
        delay = wait_time(state, SPEC, 0.0, cost=3)
        self.assertTrue(try_acquire(state, SPEC, delay, cost=3).allowed)

    def test_cost_above_burst_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wait_time(full(), SPEC, 0.0, cost=99)

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            wait_time(full(), SPEC, "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            wait_time(full(), SPEC, 0.0, cost=2.0)  # type: ignore[arg-type]


class TestMultiKeyTokenBucket(unittest.TestCase):
    def make(self) -> MultiKeyTokenBucket:
        return MultiKeyTokenBucket(
            {
                "search": BucketSpec(rate_per_second=1.0, burst=2),
                "login": BucketSpec(rate_per_second=0.5, burst=1),
            }
        )

    def test_keys_are_sorted(self) -> None:
        self.assertEqual(self.make().keys(), ["login", "search"])

    def test_keys_are_independent(self) -> None:
        bucket = self.make()
        self.assertTrue(bucket.acquire("search", 0.0).allowed)
        self.assertTrue(bucket.acquire("search", 0.0).allowed)
        self.assertFalse(bucket.acquire("search", 0.0).allowed)
        self.assertTrue(bucket.acquire("login", 0.0).allowed)

    def test_new_key_starts_full(self) -> None:
        bucket = self.make()
        self.assertEqual(bucket.available("search", 0.0), 2.0)

    def test_acquire_denial_has_retry_after(self) -> None:
        bucket = self.make()
        bucket.acquire("login", 0.0)
        result = bucket.acquire("login", 0.0)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after, 2.0)

    def test_state_persists_between_calls(self) -> None:
        bucket = self.make()
        bucket.acquire("login", 0.0)
        self.assertTrue(bucket.acquire("login", 2.0).allowed)
        self.assertFalse(bucket.acquire("login", 2.0).allowed)

    def test_available_and_wait_do_not_consume(self) -> None:
        bucket = self.make()
        bucket.acquire("login", 0.0)
        self.assertEqual(bucket.available("login", 1.0), 0.5)
        self.assertEqual(bucket.wait_time("login", 1.0), 1.0)
        self.assertEqual(bucket.available("login", 1.0), 0.5)
        self.assertEqual(bucket.wait_time("login", 1.0, cost=1), 1.0)

    def test_wait_time_zero_when_available(self) -> None:
        self.assertEqual(self.make().wait_time("search", 0.0, cost=2), 0.0)

    def test_unknown_key_raises_key_error(self) -> None:
        bucket = self.make()
        with self.assertRaises(KeyError):
            bucket.acquire("missing", 0.0)
        with self.assertRaises(KeyError):
            bucket.available("missing", 0.0)
        with self.assertRaises(KeyError):
            bucket.wait_time("missing", 0.0)

    def test_empty_or_non_string_key_rejected(self) -> None:
        bucket = self.make()
        with self.assertRaises(ValueError):
            bucket.acquire("", 0.0)
        for key in (None, 1, ("login",), ["login"], b"login"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                bucket.acquire(key, 0.0)  # type: ignore[arg-type]

    def test_time_going_backwards_rejected_per_key(self) -> None:
        bucket = self.make()
        bucket.acquire("login", 5.0)
        with self.assertRaises(ValueError):
            bucket.acquire("login", 4.0)

    def test_cost_validation_passes_through(self) -> None:
        bucket = self.make()
        with self.assertRaises(ValueError):
            bucket.acquire("login", 0.0, cost=2)
        with self.assertRaises(TypeError):
            bucket.wait_time("login", 0.0, cost="1")  # type: ignore[arg-type]

    def test_rejected_call_does_not_mutate_state(self) -> None:
        bucket = self.make()
        with self.assertRaises(ValueError):
            bucket.acquire("login", 0.0, cost=2)
        self.assertEqual(bucket.available("login", 0.0), 1.0)

    def test_bad_now_rejected(self) -> None:
        bucket = self.make()
        for now in (None, "1", True, float("nan")):
            with self.subTest(now=now), self.assertRaises((TypeError, ValueError)):
                bucket.acquire("login", now)  # type: ignore[arg-type]

    def test_constructor_validates_specs(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket({})
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket([("a", SPEC)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"a": (1.0, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket({"": SPEC})
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({1: SPEC})  # type: ignore[dict-item]

    def test_constructor_copies_specs(self) -> None:
        source = {"b": SPEC, "a": SPEC}
        bucket = MultiKeyTokenBucket(source)
        source["c"] = SPEC
        self.assertEqual(bucket.keys(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
