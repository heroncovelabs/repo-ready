import dataclasses
import unittest

from repo_ready.d30b_token_bucket_091 import (
    AcquireRequest,
    AcquireResult,
    BucketState,
    MultiKeyTokenBucket,
    TokenBucketConfig,
    refill,
    wait_time_seconds,
)


def cfg(capacity: int = 4, rate: float = 1.0) -> TokenBucketConfig:
    return TokenBucketConfig(capacity=capacity, refill_rate=rate)


class TestTokenBucketConfig(unittest.TestCase):
    def test_valid_config_stores_values(self) -> None:
        c = TokenBucketConfig(capacity=5, refill_rate=2)
        self.assertEqual(c.capacity, 5)
        self.assertEqual(c.refill_rate, 2.0)
        self.assertIsInstance(c.refill_rate, float)

    def test_frozen(self) -> None:
        c = cfg()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            c.capacity = 9  # type: ignore[misc]

    def test_capacity_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=2.0, refill_rate=1)  # type: ignore[arg-type]

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=True, refill_rate=1)  # type: ignore[arg-type]

    def test_capacity_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=0, refill_rate=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=-3, refill_rate=1)

    def test_refill_rate_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_rate="1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_rate=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1, refill_rate=True)  # type: ignore[arg-type]

    def test_refill_rate_must_be_positive_and_finite(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=0)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=-0.5)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=float("nan"))
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=float("inf"))

    def test_refill_rate_too_large_int_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_rate=10**400)


class TestRefill(unittest.TestCase):
    def test_refill_adds_elapsed_times_rate(self) -> None:
        state = refill(BucketState(tokens=0.0, updated_at=0.0), cfg(10, 2.0), 1.5)
        self.assertEqual(state, BucketState(tokens=3.0, updated_at=1.5))

    def test_refill_clips_at_capacity(self) -> None:
        state = refill(BucketState(tokens=3.0, updated_at=0.0), cfg(4, 10.0), 100.0)
        self.assertEqual(state.tokens, 4.0)

    def test_refill_same_instant_is_noop(self) -> None:
        state = refill(BucketState(tokens=1.25, updated_at=7.0), cfg(4, 1.0), 7.0)
        self.assertEqual(state, BucketState(tokens=1.25, updated_at=7.0))

    def test_refill_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1.0, updated_at=5.0), cfg(), 4.0)

    def test_refill_rejects_wrong_types(self) -> None:
        good_state = BucketState(tokens=1.0, updated_at=0.0)
        with self.assertRaises(TypeError):
            refill({"tokens": 1}, cfg(), 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(good_state, {"capacity": 1}, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(good_state, cfg(), "1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(good_state, cfg(), True)  # type: ignore[arg-type]

    def test_refill_rejects_negative_and_non_finite_time(self) -> None:
        good_state = BucketState(tokens=1.0, updated_at=0.0)
        with self.assertRaises(ValueError):
            refill(good_state, cfg(), -1.0)
        with self.assertRaises(ValueError):
            refill(good_state, cfg(), float("nan"))
        with self.assertRaises(ValueError):
            refill(good_state, cfg(), float("inf"))

    def test_refill_huge_int_time_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=1.0, updated_at=0.0), cfg(), 10**400)


class TestWaitTimeSeconds(unittest.TestCase):
    def test_zero_wait_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time_seconds(3.0, 2, 1.0), 0.0)

    def test_wait_is_deficit_over_rate(self) -> None:
        self.assertEqual(wait_time_seconds(0.5, 2, 0.5), 3.0)

    def test_wait_exact_boundary_is_zero(self) -> None:
        self.assertEqual(wait_time_seconds(2.0, 2, 1.0), 0.0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_seconds("1", 1, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            wait_time_seconds(1.0, 1.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            wait_time_seconds(1.0, 0, 1.0)
        with self.assertRaises(ValueError):
            wait_time_seconds(1.0, 1, 0.0)
        with self.assertRaises(ValueError):
            wait_time_seconds(float("nan"), 1, 1.0)
        with self.assertRaises(TypeError):
            wait_time_seconds(1.0, 1, None)  # type: ignore[arg-type]


class TestAcquireRequest(unittest.TestCase):
    def test_defaults_to_one_token(self) -> None:
        self.assertEqual(AcquireRequest(key="a", now=0).tokens, 1)

    def test_key_validation(self) -> None:
        with self.assertRaises(TypeError):
            AcquireRequest(key=1, now=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AcquireRequest(key="", now=0)

    def test_now_and_tokens_validation(self) -> None:
        with self.assertRaises(ValueError):
            AcquireRequest(key="a", now=-1)
        with self.assertRaises(TypeError):
            AcquireRequest(key="a", now=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            AcquireRequest(key="a", now=0, tokens=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AcquireRequest(key="a", now=0, tokens=0)


class TestMultiKeyTokenBucketConstruction(unittest.TestCase):
    def test_default_must_be_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg(), overrides=[("a", cfg())])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg(), overrides="ab")  # type: ignore[arg-type]

    def test_override_values_must_be_config(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg(), overrides={"a": (1, 1.0)})  # type: ignore[dict-item]

    def test_override_keys_must_be_nonempty_str(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(cfg(), overrides={3: cfg()})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(cfg(), overrides={"": cfg()})

    def test_empty_overrides_is_fine(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(), overrides={})
        self.assertEqual(bucket.keys(), ())
        bucket2 = MultiKeyTokenBucket(cfg())
        self.assertEqual(bucket2.keys(), ())

    def test_config_for_uses_override_then_default(self) -> None:
        special = cfg(1, 0.5)
        bucket = MultiKeyTokenBucket(cfg(4, 1.0), overrides={"vip": special})
        self.assertIs(bucket.config_for("vip"), special)
        self.assertEqual(bucket.config_for("other").capacity, 4)

    def test_config_for_validates_key(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        with self.assertRaises(TypeError):
            bucket.config_for(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.config_for("")


class TestMultiKeyTokenBucketBehavior(unittest.TestCase):
    def test_new_key_starts_full_burst(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(3, 1.0))
        self.assertEqual(bucket.available("a", 0), 3.0)

    def test_consume_until_empty_then_refused(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        r1 = bucket.consume("a", 0)
        r2 = bucket.consume("a", 0)
        r3 = bucket.consume("a", 0)
        self.assertEqual(
            r1, AcquireResult(key="a", allowed=True, remaining=1.0, retry_after=0.0)
        )
        self.assertEqual(
            r2, AcquireResult(key="a", allowed=True, remaining=0.0, retry_after=0.0)
        )
        self.assertFalse(r3.allowed)
        self.assertEqual(r3.remaining, 0.0)
        self.assertEqual(r3.retry_after, 1.0)

    def test_refused_request_takes_nothing(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        bucket.consume("a", 0, tokens=2)
        refused = bucket.consume("a", 0, tokens=1)
        self.assertFalse(refused.allowed)
        self.assertEqual(bucket.available("a", 0.5), 0.5)

    def test_refill_restores_tokens_over_time(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        bucket.consume("a", 0, tokens=2)
        self.assertFalse(bucket.consume("a", 0.5).allowed)
        self.assertTrue(bucket.consume("a", 1.0).allowed)

    def test_burst_ceiling_caps_idle_refill(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(3, 10.0))
        bucket.consume("a", 0, tokens=3)
        self.assertEqual(bucket.available("a", 1000.0), 3.0)

    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(1, 1.0))
        self.assertTrue(bucket.consume("a", 0).allowed)
        self.assertFalse(bucket.consume("a", 0).allowed)
        self.assertTrue(bucket.consume("b", 0).allowed)

    def test_per_key_override_applies(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(1, 1.0), overrides={"big": cfg(5, 1.0)})
        self.assertEqual(bucket.available("big", 0), 5.0)
        self.assertEqual(bucket.available("small", 0), 1.0)

    def test_multi_token_request(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        r = bucket.consume("a", 0, tokens=3)
        self.assertTrue(r.allowed)
        self.assertEqual(r.remaining, 1.0)
        refused = bucket.consume("a", 0, tokens=2)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.retry_after, 0.5)

    def test_wait_time_estimate_matches_refusal(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        bucket.consume("a", 0, tokens=4)
        self.assertEqual(bucket.wait_time("a", 0, tokens=3), 1.5)
        refused = bucket.consume("a", 0, tokens=3)
        self.assertEqual(refused.retry_after, 1.5)
        self.assertTrue(bucket.consume("a", 1.5, tokens=3).allowed)

    def test_wait_time_zero_when_available(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        self.assertEqual(bucket.wait_time("a", 0, tokens=4), 0.0)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        bucket.wait_time("a", 0, tokens=4)
        self.assertEqual(bucket.available("a", 0), 4.0)

    def test_wait_time_above_capacity_is_value_error(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        with self.assertRaises(ValueError):
            bucket.wait_time("a", 0, tokens=5)

    def test_consume_above_capacity_is_value_error(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 2.0))
        with self.assertRaises(ValueError):
            bucket.consume("a", 0, tokens=5)
        self.assertEqual(bucket.keys(), ())

    def test_time_cannot_go_backwards_for_key(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.consume("a", 10)
        with self.assertRaises(ValueError):
            bucket.consume("a", 9)
        with self.assertRaises(ValueError):
            bucket.available("a", 9)

    def test_other_keys_unaffected_by_time_rule(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        bucket.consume("a", 10)
        self.assertTrue(bucket.consume("b", 1).allowed)


class TestMultiKeyTokenBucketValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = MultiKeyTokenBucket(cfg())

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.consume(["a"], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.bucket.available(b"a", 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.bucket.wait_time(1, 0)  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.consume("", 0)

    def test_now_must_be_real_number(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.consume("a", "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.bucket.consume("a", False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.bucket.available("a", None)  # type: ignore[arg-type]

    def test_now_must_be_finite_and_non_negative(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.consume("a", -0.1)
        with self.assertRaises(ValueError):
            self.bucket.consume("a", float("nan"))
        with self.assertRaises(ValueError):
            self.bucket.consume("a", float("-inf"))

    def test_huge_int_now_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.bucket.consume("a", 10**400)

    def test_tokens_must_be_positive_int(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.consume("a", 0, tokens=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.bucket.consume("a", 0, tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.bucket.consume("a", 0, tokens=0)
        with self.assertRaises(ValueError):
            self.bucket.consume("a", 0, tokens=-1)

    def test_failed_validation_creates_no_bucket(self) -> None:
        with self.assertRaises(TypeError):
            self.bucket.consume(5, 0)  # type: ignore[arg-type]
        self.assertEqual(self.bucket.keys(), ())


class TestConsumeBatch(unittest.TestCase):
    def test_results_follow_input_order(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(1, 1.0))
        results = bucket.consume_batch(
            [
                AcquireRequest(key="b", now=0),
                AcquireRequest(key="a", now=0),
                AcquireRequest(key="a", now=0),
            ]
        )
        self.assertEqual([r.key for r in results], ["b", "a", "a"])
        self.assertEqual([r.allowed for r in results], [True, True, False])

    def test_empty_batch_returns_empty_tuple(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        self.assertEqual(bucket.consume_batch([]), ())
        self.assertEqual(bucket.keys(), ())

    def test_generator_input_accepted(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        results = bucket.consume_batch(AcquireRequest(key="a", now=i) for i in range(2))
        self.assertEqual(len(results), 2)

    def test_non_iterable_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        with self.assertRaises(TypeError):
            bucket.consume_batch(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.consume_batch(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.consume_batch("ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.consume_batch({"key": "a"})  # type: ignore[arg-type]

    def test_malformed_record_rejected_and_nothing_applied(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        with self.assertRaises(TypeError):
            bucket.consume_batch(
                [AcquireRequest(key="a", now=0), {"key": "b", "now": 0}]  # type: ignore[list-item]
            )
        self.assertEqual(bucket.keys(), ())

    def test_list_record_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        with self.assertRaises(TypeError):
            bucket.consume_batch([["a", 0, 1]])  # type: ignore[list-item]

    def test_over_capacity_record_rejected_before_any_change(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        with self.assertRaises(ValueError):
            bucket.consume_batch(
                [AcquireRequest(key="a", now=0), AcquireRequest(key="a", now=0, tokens=3)]
            )
        self.assertEqual(bucket.keys(), ())

    def test_time_violation_mid_batch_rolls_back(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(2, 1.0))
        bucket.consume("a", 3, tokens=1)
        before = bucket.snapshot()
        with self.assertRaises(ValueError):
            bucket.consume_batch(
                [AcquireRequest(key="b", now=5), AcquireRequest(key="a", now=2)]
            )
        self.assertEqual(bucket.snapshot(), before)


class TestSnapshotAndOrdering(unittest.TestCase):
    def test_keys_sorted(self) -> None:
        bucket = MultiKeyTokenBucket(cfg())
        for key in ["zeta", "alpha", "mid"]:
            bucket.consume(key, 0)
        self.assertEqual(bucket.keys(), ("alpha", "mid", "zeta"))

    def test_snapshot_sorted_and_typed(self) -> None:
        bucket = MultiKeyTokenBucket(cfg(4, 1.0))
        bucket.consume("b", 2, tokens=1)
        bucket.consume("a", 1, tokens=2)
        snap = bucket.snapshot()
        self.assertEqual([k for k, _ in snap], ["a", "b"])
        self.assertEqual(snap[0][1], BucketState(tokens=2.0, updated_at=1.0))
        self.assertEqual(snap[1][1], BucketState(tokens=3.0, updated_at=2.0))

    def test_snapshot_empty(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(cfg()).snapshot(), ())


if __name__ == "__main__":
    unittest.main()
