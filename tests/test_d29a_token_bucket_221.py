import unittest

from repo_ready.d29a_token_bucket_221 import (
    AcquireResult,
    BucketSpec,
    BucketState,
    MultiKeyTokenBucket,
    TokenBucketError,
    UnknownBucketKeyError,
    make_spec,
)


def _bucket(**overrides):
    record = {"key": "api", "rate": 2.0, "capacity": 4.0}
    record.update(overrides)
    return MultiKeyTokenBucket([record])


class TestMakeSpec(unittest.TestCase):
    def test_defaults_initial_to_capacity(self) -> None:
        spec = make_spec({"key": "a", "rate": 1, "capacity": 5})
        self.assertEqual(spec, BucketSpec(key="a", rate=1.0, capacity=5.0, initial=5.0))

    def test_explicit_initial_is_kept(self) -> None:
        spec = make_spec({"key": "a", "rate": 1, "capacity": 5, "initial": 0})
        self.assertEqual(spec.initial, 0.0)

    def test_rejects_non_mapping(self) -> None:
        for record in (None, ["a", 1, 1], "key"):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    make_spec(record)

    def test_rejects_missing_fields(self) -> None:
        for record in (
            {"rate": 1, "capacity": 1},
            {"key": "a", "capacity": 1},
            {"key": "a", "rate": 1},
        ):
            with self.subTest(record=record):
                with self.assertRaises(TokenBucketError):
                    make_spec(record)

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_spec({"key": "a", "rate": 1, "capacity": 1, "burst": 3})

    def test_rejects_bad_keys(self) -> None:
        for key in ("", 0, None, ["a"], b"a"):
            with self.subTest(key=key):
                with self.assertRaises((TypeError, TokenBucketError)):
                    make_spec({"key": key, "rate": 1, "capacity": 1})

    def test_rejects_bool_and_non_numeric_values(self) -> None:
        for field in ("rate", "capacity", "initial"):
            for value in (True, False, "2", [2], {"x": 1}):
                with self.subTest(field=field, value=value):
                    record = {"key": "a", "rate": 1, "capacity": 1}
                    record[field] = value
                    with self.assertRaises(TypeError):
                        make_spec(record)

    def test_rejects_non_positive_rate_and_capacity(self) -> None:
        for field in ("rate", "capacity"):
            for value in (0, -1, -0.5):
                with self.subTest(field=field, value=value):
                    record = {"key": "a", "rate": 1, "capacity": 1}
                    record[field] = value
                    with self.assertRaises(TokenBucketError):
                        make_spec(record)

    def test_rejects_non_finite_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(TokenBucketError):
                    make_spec({"key": "a", "rate": value, "capacity": 1})

    def test_rejects_integer_too_large_for_float(self) -> None:
        huge = 10**400
        with self.assertRaises(TokenBucketError):
            make_spec({"key": "a", "rate": huge, "capacity": 1})
        with self.assertRaises(TokenBucketError):
            make_spec({"key": "a", "rate": 1, "capacity": huge})

    def test_initial_must_be_within_zero_and_capacity(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_spec({"key": "a", "rate": 1, "capacity": 2, "initial": 2.5})
        with self.assertRaises(TokenBucketError):
            make_spec({"key": "a", "rate": 1, "capacity": 2, "initial": -0.1})
        self.assertEqual(
            make_spec({"key": "a", "rate": 1, "capacity": 2, "initial": 2}).initial,
            2.0,
        )


class TestConstruction(unittest.TestCase):
    def test_accepts_spec_instances(self) -> None:
        bucket = MultiKeyTokenBucket([BucketSpec("a", 1.0, 2.0, 2.0)])
        self.assertEqual(bucket.keys, ("a",))

    def test_empty_specs_are_allowed(self) -> None:
        bucket = MultiKeyTokenBucket([])
        self.assertEqual(bucket.keys, ())
        self.assertEqual(bucket.snapshot(0), ())

    def test_rejects_non_iterable_specs(self) -> None:
        for specs in (None, 5, "abc", {"key": "a"}):
            with self.subTest(specs=specs):
                with self.assertRaises(TypeError):
                    MultiKeyTokenBucket(specs)

    def test_rejects_wrong_item_types(self) -> None:
        for item in (None, ("a", 1, 1), 3):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    MultiKeyTokenBucket([item])

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(TokenBucketError):
            MultiKeyTokenBucket(
                [
                    {"key": "a", "rate": 1, "capacity": 1},
                    BucketSpec("a", 2.0, 2.0, 2.0),
                ]
            )

    def test_revalidates_hand_built_spec(self) -> None:
        with self.assertRaises(TokenBucketError):
            MultiKeyTokenBucket([BucketSpec("a", -1.0, 2.0, 2.0)])
        with self.assertRaises(TokenBucketError):
            MultiKeyTokenBucket([BucketSpec("a", 1.0, 2.0, 3.0)])
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket([BucketSpec("a", True, 2.0, 2.0)])

    def test_keys_are_sorted(self) -> None:
        bucket = MultiKeyTokenBucket(
            [
                {"key": "zeta", "rate": 1, "capacity": 1},
                {"key": "alpha", "rate": 1, "capacity": 1},
                {"key": "mid", "rate": 1, "capacity": 1},
            ]
        )
        self.assertEqual(bucket.keys, ("alpha", "mid", "zeta"))

    def test_spec_lookup(self) -> None:
        bucket = _bucket(initial=1)
        self.assertEqual(bucket.spec("api").initial, 1.0)


class TestAcquireAndRefill(unittest.TestCase):
    def test_starts_full_and_consumes(self) -> None:
        bucket = _bucket()
        result = bucket.try_acquire("api", 0)
        self.assertEqual(
            result,
            AcquireResult(
                key="api", allowed=True, cost=1.0, tokens_remaining=3.0, retry_after_s=0.0
            ),
        )

    def test_burst_ceiling_limits_consecutive_acquires(self) -> None:
        bucket = _bucket()
        allowed = [bucket.try_acquire("api", 0).allowed for _ in range(6)]
        self.assertEqual(allowed, [True, True, True, True, False, False])

    def test_denied_acquire_does_not_consume(self) -> None:
        bucket = _bucket(initial=0.5)
        denied = bucket.try_acquire("api", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.tokens_remaining, 0.5)
        self.assertEqual(bucket.state("api", 0).tokens, 0.5)

    def test_refill_is_linear_and_capped(self) -> None:
        bucket = _bucket(initial=0)
        self.assertEqual(bucket.state("api", 1).tokens, 2.0)
        self.assertEqual(bucket.state("api", 100).tokens, 4.0)

    def test_retry_after_matches_refill_rate(self) -> None:
        bucket = _bucket(initial=0)
        result = bucket.try_acquire("api", 0, cost=3)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after_s, 1.5)
        self.assertTrue(bucket.try_acquire("api", 1.5, cost=3).allowed)

    def test_wait_time_zero_when_available(self) -> None:
        bucket = _bucket()
        self.assertEqual(bucket.wait_time("api", 0), 0.0)
        self.assertEqual(bucket.wait_time("api", 0, cost=4), 0.0)

    def test_wait_time_for_empty_bucket(self) -> None:
        bucket = _bucket(initial=0)
        self.assertEqual(bucket.wait_time("api", 0), 0.5)
        self.assertEqual(bucket.wait_time("api", 0.25), 0.25)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = _bucket()
        bucket.wait_time("api", 0, cost=2)
        self.assertEqual(bucket.state("api", 0).tokens, 4.0)

    def test_fractional_cost(self) -> None:
        bucket = _bucket(initial=0)
        self.assertEqual(bucket.wait_time("api", 0, cost=0.5), 0.25)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        bucket = _bucket()
        self.assertTrue(bucket.try_acquire("api", 0, cost=4).allowed)

    def test_cost_above_capacity_is_rejected(self) -> None:
        bucket = _bucket()
        with self.assertRaises(TokenBucketError):
            bucket.try_acquire("api", 0, cost=4.5)
        with self.assertRaises(TokenBucketError):
            bucket.wait_time("api", 0, cost=5)

    def test_invalid_cost_is_rejected(self) -> None:
        bucket = _bucket()
        for cost in (0, -1, True, "1", None, float("nan")):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, TokenBucketError)):
                    bucket.try_acquire("api", 0, cost=cost)

    def test_refill_is_deterministic_across_instances(self) -> None:
        def run() -> list[bool]:
            bucket = _bucket()
            return [bucket.try_acquire("api", t * 0.3).allowed for t in range(20)]

        self.assertEqual(run(), run())


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(
            [
                {"key": "a", "rate": 1, "capacity": 1},
                {"key": "b", "rate": 1, "capacity": 3},
            ]
        )
        self.assertTrue(bucket.try_acquire("a", 0).allowed)
        self.assertFalse(bucket.try_acquire("a", 0).allowed)
        self.assertTrue(bucket.try_acquire("b", 0).allowed)
        self.assertEqual(bucket.state("b", 0).tokens, 2.0)

    def test_unknown_key_raises(self) -> None:
        bucket = _bucket()
        with self.assertRaises(UnknownBucketKeyError):
            bucket.try_acquire("missing", 0)
        with self.assertRaises(KeyError):
            bucket.state("missing", 0)
        with self.assertRaises(UnknownBucketKeyError):
            bucket.wait_time("missing", 0)

    def test_bad_key_argument_is_rejected(self) -> None:
        bucket = _bucket()
        with self.assertRaises(TypeError):
            bucket.state(None, 0)
        with self.assertRaises(TokenBucketError):
            bucket.state("", 0)
        with self.assertRaises(TypeError):
            bucket.state(["api"], 0)

    def test_snapshot_is_sorted_and_refilled(self) -> None:
        bucket = MultiKeyTokenBucket(
            [
                {"key": "z", "rate": 1, "capacity": 5, "initial": 0},
                {"key": "a", "rate": 2, "capacity": 5, "initial": 1},
            ]
        )
        snap = bucket.snapshot(2)
        self.assertEqual(
            snap,
            (
                BucketState(key="a", tokens=5.0, updated_at=2.0),
                BucketState(key="z", tokens=2.0, updated_at=2.0),
            ),
        )

    def test_snapshot_does_not_depend_on_spec_order(self) -> None:
        records = [
            {"key": "b", "rate": 1, "capacity": 2},
            {"key": "a", "rate": 3, "capacity": 4, "initial": 1},
        ]
        forward = MultiKeyTokenBucket(records).snapshot(1)
        backward = MultiKeyTokenBucket(list(reversed(records))).snapshot(1)
        self.assertEqual(forward, backward)


class TestTimeValidation(unittest.TestCase):
    def test_time_cannot_move_backwards(self) -> None:
        bucket = _bucket()
        bucket.try_acquire("api", 5)
        with self.assertRaises(TokenBucketError):
            bucket.try_acquire("api", 4)
        with self.assertRaises(TokenBucketError):
            bucket.state("api", 4.9)

    def test_failed_backwards_call_leaves_state_intact(self) -> None:
        bucket = _bucket(initial=2)
        bucket.state("api", 3)
        with self.assertRaises(TokenBucketError):
            bucket.state("api", 1)
        self.assertEqual(bucket.state("api", 3).tokens, 4.0)

    def test_same_instant_is_allowed(self) -> None:
        bucket = _bucket()
        bucket.try_acquire("api", 1)
        self.assertTrue(bucket.try_acquire("api", 1).allowed)

    def test_rejects_invalid_now(self) -> None:
        bucket = _bucket()
        for now in (-1, True, None, "1", float("nan"), float("inf"), 10**400):
            with self.subTest(now=now):
                with self.assertRaises((TypeError, TokenBucketError)):
                    bucket.state("api", now)
                with self.assertRaises((TypeError, TokenBucketError)):
                    bucket.try_acquire("api", now)
                with self.assertRaises((TypeError, TokenBucketError)):
                    bucket.snapshot(now)

    def test_accepts_zero_and_integer_time(self) -> None:
        bucket = _bucket()
        self.assertEqual(bucket.state("api", 0).updated_at, 0.0)
        self.assertEqual(bucket.state("api", 7).updated_at, 7.0)


class TestErrorMessages(unittest.TestCase):
    def test_unknown_key_message_is_plain(self) -> None:
        bucket = _bucket()
        with self.assertRaises(UnknownBucketKeyError) as ctx:
            bucket.state("missing", 0)
        self.assertEqual(str(ctx.exception), "unknown bucket key 'missing'")


if __name__ == "__main__":
    unittest.main()
