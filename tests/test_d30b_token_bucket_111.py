import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d30b_token_bucket_111 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    BucketStatus,
    TokenBucketError,
    TokenBucketLimiter,
    UnknownBucketKeyError,
    limiter_from_records,
)


def make_limiter() -> TokenBucketLimiter:
    # "api": 5 burst, 1 token per 1000 ms.  "bulk": 2 burst, 2 tokens per 1000 ms.
    return TokenBucketLimiter(
        {
            "api": BucketConfig(capacity=5, refill_tokens=1, refill_period_ms=1000),
            "bulk": BucketConfig(capacity=2, refill_tokens=2, refill_period_ms=1000),
        }
    )


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_frozen(self) -> None:
        config = BucketConfig(capacity=3, refill_tokens=1, refill_period_ms=10)
        self.assertEqual(config.capacity, 3)
        with self.assertRaises(FrozenInstanceError):
            config.capacity = 4  # type: ignore[misc]

    def test_capacity_minimum(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=0, refill_tokens=1, refill_period_ms=1)

    def test_refill_tokens_minimum(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_tokens=0, refill_period_ms=1)

    def test_refill_period_minimum(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_tokens=1, refill_period_ms=0)

    def test_negative_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=-1, refill_tokens=1, refill_period_ms=1)

    def test_float_capacity_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=2.0, refill_tokens=1, refill_period_ms=1)  # type: ignore[arg-type]

    def test_bool_refill_tokens_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_tokens=True, refill_period_ms=1)  # type: ignore[arg-type]

    def test_string_refill_period_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_tokens=1, refill_period_ms="1")  # type: ignore[arg-type]


class TestBucketState(unittest.TestCase):
    def test_valid_state(self) -> None:
        state = BucketState(tokens=Fraction(3, 2), updated_at_ms=7)
        self.assertEqual(state.tokens, Fraction(3, 2))

    def test_tokens_must_be_fraction(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=1.5, updated_at_ms=0)  # type: ignore[arg-type]

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=Fraction(1), updated_at_ms=-1)


class TestLimiterConstruction(unittest.TestCase):
    def test_keys_are_sorted(self) -> None:
        self.assertEqual(make_limiter().keys(), ("api", "bulk"))

    def test_empty_configs_allowed(self) -> None:
        limiter = TokenBucketLimiter({})
        self.assertEqual(limiter.keys(), ())
        self.assertEqual(limiter.status(0), ())

    def test_empty_configs_reject_every_key(self) -> None:
        with self.assertRaises(UnknownBucketKeyError):
            TokenBucketLimiter({}).try_acquire("api", 0)

    def test_configs_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter([("api", BucketConfig(1, 1, 1))])  # type: ignore[arg-type]

    def test_config_value_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"api": {"capacity": 1}})  # type: ignore[dict-item]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({1: BucketConfig(1, 1, 1)})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"": BucketConfig(1, 1, 1)})


class TestTryAcquire(unittest.TestCase):
    def test_bucket_starts_full_and_drains(self) -> None:
        limiter = make_limiter()
        results = [limiter.try_acquire("api", 0) for _ in range(6)]
        self.assertEqual([r.allowed for r in results], [True] * 5 + [False])
        self.assertEqual([r.remaining for r in results], [4, 3, 2, 1, 0, 0])
        self.assertIsInstance(results[0], AcquireResult)

    def test_denied_result_reports_retry_after(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        denied = limiter.try_acquire("api", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 1000)
        self.assertEqual(denied.cost, 1)

    def test_refill_restores_tokens_over_time(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        self.assertFalse(limiter.try_acquire("api", 999).allowed)
        self.assertTrue(limiter.try_acquire("api", 1000).allowed)

    def test_fractional_refill_accumulates_exactly(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        # 1 token per 1000 ms: 400 ms gives 0.4, 800 ms gives 0.8, 1200 ms gives 1.2.
        self.assertFalse(limiter.try_acquire("api", 400).allowed)
        self.assertFalse(limiter.try_acquire("api", 800).allowed)
        self.assertTrue(limiter.try_acquire("api", 1200).allowed)
        self.assertEqual(limiter.available_tokens("api", 1200), 0)

    def test_refill_is_capped_at_capacity(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.available_tokens("api", 10**12), 5)
        self.assertEqual(limiter.available_tokens("bulk", 10**12), 2)

    def test_buckets_are_independent(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        self.assertFalse(limiter.try_acquire("api", 0).allowed)
        self.assertTrue(limiter.try_acquire("bulk", 0).allowed)

    def test_multi_token_cost(self) -> None:
        limiter = make_limiter()
        first = limiter.try_acquire("bulk", 0, cost=2)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 0)
        denied = limiter.try_acquire("bulk", 0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 500)

    def test_denied_request_does_not_consume(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("bulk", 0, cost=1)
        self.assertFalse(limiter.try_acquire("bulk", 0, cost=2).allowed)
        self.assertEqual(limiter.available_tokens("bulk", 0), 1)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter().try_acquire("bulk", 0, cost=3)

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter().try_acquire("api", 0, cost=0)

    def test_cost_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().try_acquire("api", 0, cost=1.0)  # type: ignore[arg-type]

    def test_cost_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().try_acquire("api", 0, cost=True)  # type: ignore[arg-type]

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(UnknownBucketKeyError):
            make_limiter().try_acquire("missing", 0)

    def test_unknown_key_error_is_token_bucket_error(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().try_acquire("missing", 0)

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().try_acquire(None, 0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter().try_acquire("", 0)

    def test_now_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().try_acquire("api", 1.0)  # type: ignore[arg-type]

    def test_now_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().try_acquire("api", False)  # type: ignore[arg-type]

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_limiter().try_acquire("api", -1)

    def test_huge_now_is_exact(self) -> None:
        limiter = make_limiter()
        self.assertTrue(limiter.try_acquire("api", 10**30).allowed)


class TestClockMonotonicity(unittest.TestCase):
    def test_time_going_backwards_rejected(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("api", 500)
        with self.assertRaises(ValueError):
            limiter.try_acquire("api", 499)

    def test_reads_also_respect_clock(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("api", 500)
        with self.assertRaises(ValueError):
            limiter.available_tokens("api", 0)
        with self.assertRaises(ValueError):
            limiter.wait_time_ms("api", 0)
        with self.assertRaises(ValueError):
            limiter.status(0)

    def test_same_instant_allowed(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("api", 500)
        self.assertTrue(limiter.try_acquire("api", 500).allowed)

    def test_rejected_call_does_not_move_clock(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("api", 500)
        with self.assertRaises(UnknownBucketKeyError):
            limiter.try_acquire("missing", 900)
        self.assertEqual(limiter.available_tokens("api", 500), 4)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(make_limiter().wait_time_ms("api", 0), 0)

    def test_estimate_matches_retry_after(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        estimate = limiter.wait_time_ms("api", 0)
        self.assertEqual(estimate, 1000)
        self.assertFalse(limiter.try_acquire("api", estimate - 1).allowed)
        self.assertTrue(limiter.try_acquire("api", estimate).allowed)

    def test_wait_rounds_up_partial_milliseconds(self) -> None:
        # Capacity 1, refilling 3 tokens per 1000 ms: one token needs ceil(1000/3) = 334 ms.
        limiter = TokenBucketLimiter({"k": BucketConfig(1, 3, 1000)})
        limiter.try_acquire("k", 0)
        self.assertEqual(limiter.wait_time_ms("k", 0), 334)

    def test_wait_does_not_consume(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        limiter.wait_time_ms("api", 0)
        limiter.wait_time_ms("api", 0)
        self.assertEqual(limiter.wait_time_ms("api", 1000), 0)

    def test_wait_for_multi_token_cost(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("bulk", 0, cost=2)
        self.assertEqual(limiter.wait_time_ms("bulk", 0, cost=2), 1000)
        self.assertEqual(limiter.wait_time_ms("bulk", 0, cost=1), 500)

    def test_wait_validates_cost_and_key(self) -> None:
        limiter = make_limiter()
        with self.assertRaises(ValueError):
            limiter.wait_time_ms("bulk", 0, cost=3)
        with self.assertRaises(UnknownBucketKeyError):
            limiter.wait_time_ms("nope", 0)
        with self.assertRaises(TypeError):
            limiter.wait_time_ms("api", 0, cost="1")  # type: ignore[arg-type]


class TestAvailability(unittest.TestCase):
    def test_available_tokens_floors_fraction(self) -> None:
        limiter = make_limiter()
        for _ in range(5):
            limiter.try_acquire("api", 0)
        self.assertEqual(limiter.available_tokens("api", 1500), 1)

    def test_available_tokens_does_not_consume(self) -> None:
        limiter = make_limiter()
        limiter.available_tokens("api", 0)
        self.assertEqual(limiter.available_tokens("api", 0), 5)

    def test_available_tokens_unknown_key(self) -> None:
        with self.assertRaises(UnknownBucketKeyError):
            make_limiter().available_tokens("nope", 0)

    def test_status_sorted_by_key(self) -> None:
        limiter = make_limiter()
        limiter.try_acquire("api", 0)
        status = limiter.status(0)
        self.assertEqual(
            status,
            (
                BucketStatus(key="api", available=4, capacity=5),
                BucketStatus(key="bulk", available=2, capacity=2),
            ),
        )

    def test_status_is_repeatable(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.status(0), limiter.status(0))


class TestLimiterFromRecords(unittest.TestCase):
    def record(self, key: str = "api", **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "key": key,
            "capacity": 5,
            "refill_tokens": 1,
            "refill_period_ms": 1000,
        }
        base.update(overrides)
        return base

    def test_builds_limiter(self) -> None:
        limiter = limiter_from_records([self.record("b"), self.record("a")])
        self.assertEqual(limiter.keys(), ("a", "b"))
        self.assertEqual(limiter.available_tokens("a", 0), 5)

    def test_empty_list_gives_empty_limiter(self) -> None:
        self.assertEqual(limiter_from_records([]).keys(), ())

    def test_tuple_accepted(self) -> None:
        self.assertEqual(limiter_from_records((self.record(),)).keys(), ("api",))

    def test_records_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records(self.record())  # type: ignore[arg-type]

    def test_string_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records("api")  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records([["api", 5, 1, 1000]])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        record = self.record()
        del record["refill_tokens"]
        with self.assertRaises(ValueError):
            limiter_from_records([record])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter_from_records([self.record(extra=1)])

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter_from_records([self.record("a"), self.record("a")])

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records([self.record(key=["a"])])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter_from_records([self.record("")])

    def test_bad_capacity_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records([self.record(capacity="5")])
        with self.assertRaises(ValueError):
            limiter_from_records([self.record(capacity=0)])

    def test_list_key_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            limiter_from_records([{"key": ["x"], "capacity": 1, "refill_tokens": 1, "refill_period_ms": 1}])


if __name__ == "__main__":
    unittest.main()
