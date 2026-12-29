import dataclasses
import unittest

from repo_ready.d29a_token_bucket_081 import (
    MAX_BURST,
    AcquireResult,
    BucketState,
    TokenBucketLimiter,
    TokenBucketPolicy,
    parse_policy_records,
)


def _limiter(rate: float = 2.0, burst: int = 4, **kwargs) -> TokenBucketLimiter:
    return TokenBucketLimiter(TokenBucketPolicy(rate_per_s=rate, burst=burst), **kwargs)


class TestPolicy(unittest.TestCase):
    def test_valid_policy_is_stored(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=3, burst=5)
        self.assertEqual(policy.rate_per_s, 3.0)
        self.assertIsInstance(policy.rate_per_s, float)
        self.assertEqual(policy.burst, 5)

    def test_rejects_non_numeric_rate(self) -> None:
        for rate in ("1", None, True, [1]):
            with self.subTest(rate=rate):
                with self.assertRaises(TypeError):
                    TokenBucketPolicy(rate_per_s=rate, burst=1)

    def test_rejects_non_positive_rate(self) -> None:
        for rate in (0, 0.0, -1, -0.5):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucketPolicy(rate_per_s=rate, burst=1)

    def test_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    TokenBucketPolicy(rate_per_s=rate, burst=1)

    def test_rejects_huge_integer_rate_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketPolicy(rate_per_s=10**400, burst=1)

    def test_rejects_non_integer_burst(self) -> None:
        for burst in (2.0, "2", None, True, False):
            with self.subTest(burst=burst):
                with self.assertRaises(TypeError):
                    TokenBucketPolicy(rate_per_s=1, burst=burst)

    def test_rejects_out_of_range_burst(self) -> None:
        for burst in (0, -1, MAX_BURST + 1, 10**400):
            with self.subTest(burst=burst):
                with self.assertRaises(ValueError):
                    TokenBucketPolicy(rate_per_s=1, burst=burst)

    def test_burst_boundaries_are_accepted(self) -> None:
        self.assertEqual(TokenBucketPolicy(rate_per_s=1, burst=1).burst, 1)
        self.assertEqual(TokenBucketPolicy(rate_per_s=1, burst=MAX_BURST).burst, MAX_BURST)

    def test_policy_is_frozen(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=1, burst=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.burst = 2  # type: ignore[misc]


class TestAcquire(unittest.TestCase):
    def test_starts_full_and_debits(self) -> None:
        limiter = _limiter(rate=2.0, burst=4)
        result = limiter.try_acquire("a", now=0)
        self.assertEqual(result, AcquireResult("a", True, 1, 3.0, 0.0))

    def test_burst_ceiling_denies_after_exhaustion(self) -> None:
        limiter = _limiter(rate=2.0, burst=3)
        allowed = [limiter.try_acquire("a", now=0).allowed for _ in range(4)]
        self.assertEqual(allowed, [True, True, True, False])

    def test_denied_reports_retry_after(self) -> None:
        limiter = _limiter(rate=2.0, burst=1)
        limiter.try_acquire("a", now=0)
        denied = limiter.try_acquire("a", now=0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 0.5)
        self.assertEqual(denied.remaining, 0.0)

    def test_denied_does_not_debit(self) -> None:
        limiter = _limiter(rate=1.0, burst=2)
        limiter.try_acquire("a", now=0, cost=2)
        limiter.try_acquire("a", now=0)
        self.assertEqual(limiter.peek("a", now=0), 0.0)
        self.assertTrue(limiter.try_acquire("a", now=1).allowed)

    def test_refill_restores_tokens_over_time(self) -> None:
        limiter = _limiter(rate=2.0, burst=4)
        limiter.try_acquire("a", now=0, cost=4)
        self.assertFalse(limiter.try_acquire("a", now=0.49).allowed)
        self.assertTrue(limiter.try_acquire("a", now=0.5).allowed)

    def test_refill_is_capped_at_burst(self) -> None:
        limiter = _limiter(rate=10.0, burst=3)
        limiter.try_acquire("a", now=0)
        self.assertEqual(limiter.peek("a", now=1000), 3.0)

    def test_multi_cost_acquire(self) -> None:
        limiter = _limiter(rate=1.0, burst=5)
        result = limiter.try_acquire("a", now=0, cost=3)
        self.assertEqual(result.remaining, 2.0)
        self.assertEqual(result.cost, 3)
        denied = limiter.try_acquire("a", now=0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 1.0)

    def test_cost_above_burst_is_rejected(self) -> None:
        limiter = _limiter(rate=1.0, burst=2)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", now=0, cost=3)

    def test_invalid_cost_types_and_values(self) -> None:
        limiter = _limiter()
        for cost in (0, -1, 1.0, "1", True, None):
            with self.subTest(cost=cost):
                with self.assertRaises((TypeError, ValueError)):
                    limiter.try_acquire("a", now=0, cost=cost)

    def test_result_is_frozen(self) -> None:
        result = _limiter().try_acquire("a", now=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.allowed = False  # type: ignore[misc]


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        limiter = _limiter(rate=1.0, burst=1)
        self.assertTrue(limiter.try_acquire("a", now=0).allowed)
        self.assertFalse(limiter.try_acquire("a", now=0).allowed)
        self.assertTrue(limiter.try_acquire("b", now=0).allowed)

    def test_overrides_apply_per_key(self) -> None:
        limiter = _limiter(
            rate=1.0,
            burst=1,
            overrides={"vip": TokenBucketPolicy(rate_per_s=5.0, burst=3)},
        )
        self.assertEqual(limiter.policy_for("vip").burst, 3)
        self.assertEqual(limiter.policy_for("other").burst, 1)
        self.assertEqual(limiter.peek("vip", now=0), 3.0)
        self.assertEqual(limiter.peek("other", now=0), 1.0)

    def test_empty_overrides_mapping_is_accepted(self) -> None:
        limiter = _limiter(overrides={})
        self.assertEqual(limiter.policy_for("x").burst, 4)

    def test_keys_lists_tracked_keys_sorted(self) -> None:
        limiter = _limiter()
        for key in ("zeta", "alpha", "mid"):
            limiter.try_acquire(key, now=0)
        self.assertEqual(limiter.keys(), ("alpha", "mid", "zeta"))

    def test_snapshot_is_sorted_and_read_only(self) -> None:
        limiter = _limiter()
        limiter.try_acquire("b", now=0)
        limiter.try_acquire("a", now=0)
        snap = limiter.snapshot()
        self.assertEqual(list(snap), ["a", "b"])
        self.assertEqual(snap["a"], BucketState(tokens=3.0, updated_at=0.0))
        with self.assertRaises(TypeError):
            snap["c"] = BucketState(0.0, 0.0)  # type: ignore[index]

    def test_state_returns_none_for_unknown_key(self) -> None:
        self.assertIsNone(_limiter().state("nope"))


class TestPeekAndWait(unittest.TestCase):
    def test_peek_does_not_mutate(self) -> None:
        limiter = _limiter(rate=1.0, burst=2)
        limiter.try_acquire("a", now=0, cost=2)
        self.assertEqual(limiter.peek("a", now=1), 1.0)
        self.assertEqual(limiter.state("a"), BucketState(tokens=0.0, updated_at=0.0))

    def test_wait_time_zero_when_available(self) -> None:
        limiter = _limiter(rate=1.0, burst=2)
        self.assertEqual(limiter.wait_time("a", now=0), 0.0)

    def test_wait_time_estimates_refill(self) -> None:
        limiter = _limiter(rate=2.0, burst=4)
        limiter.try_acquire("a", now=0, cost=4)
        self.assertEqual(limiter.wait_time("a", now=0), 0.5)
        self.assertEqual(limiter.wait_time("a", now=0.25), 0.25)
        self.assertEqual(limiter.wait_time("a", now=0, cost=2), 1.0)

    def test_wait_time_matches_retry_after(self) -> None:
        limiter = _limiter(rate=3.0, burst=1)
        limiter.try_acquire("a", now=0)
        expected = limiter.wait_time("a", now=0)
        denied = limiter.try_acquire("a", now=0)
        self.assertEqual(denied.retry_after_s, expected)

    def test_wait_time_rejects_cost_above_burst(self) -> None:
        with self.assertRaises(ValueError):
            _limiter(burst=2).wait_time("a", now=0, cost=3)

    def test_wait_time_rejects_invalid_cost(self) -> None:
        with self.assertRaises(TypeError):
            _limiter().wait_time("a", now=0, cost=1.5)


class TestTimeValidation(unittest.TestCase):
    def test_now_accepts_int_and_float(self) -> None:
        limiter = _limiter()
        self.assertTrue(limiter.try_acquire("a", now=0).allowed)
        self.assertTrue(limiter.try_acquire("a", now=0.0).allowed)

    def test_now_rejects_bad_types(self) -> None:
        limiter = _limiter()
        for now in ("0", None, True, [0]):
            with self.subTest(now=now):
                with self.assertRaises(TypeError):
                    limiter.try_acquire("a", now=now)

    def test_now_rejects_negative_and_non_finite(self) -> None:
        limiter = _limiter()
        for now in (-1, -0.001, float("nan"), float("inf")):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    limiter.try_acquire("a", now=now)

    def test_now_rejects_huge_integer_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            _limiter().try_acquire("a", now=10**400)

    def test_clock_moving_backwards_is_rejected_per_key(self) -> None:
        limiter = _limiter()
        limiter.try_acquire("a", now=5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", now=4)
        with self.assertRaises(ValueError):
            limiter.peek("a", now=4)
        # Other keys have their own clocks.
        self.assertTrue(limiter.try_acquire("b", now=4).allowed)

    def test_denied_call_still_stores_refilled_level(self) -> None:
        limiter = _limiter(rate=1.0, burst=2)
        limiter.try_acquire("a", now=0, cost=2)
        limiter.try_acquire("a", now=1, cost=2)  # denied, refilled to 1.0
        self.assertEqual(limiter.state("a"), BucketState(tokens=1.0, updated_at=1.0))


class TestKeyValidation(unittest.TestCase):
    def test_key_must_be_string(self) -> None:
        limiter = _limiter()
        for key in (1, None, ["a"], b"a"):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    limiter.try_acquire(key, now=0)  # type: ignore[arg-type]

    def test_key_must_be_non_empty(self) -> None:
        limiter = _limiter()
        with self.assertRaises(ValueError):
            limiter.try_acquire("", now=0)
        with self.assertRaises(ValueError):
            limiter.peek("", now=0)


class TestConstructorValidation(unittest.TestCase):
    def test_default_policy_must_be_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"rate_per_s": 1, "burst": 1})  # type: ignore[arg-type]

    def test_overrides_must_be_mapping_or_none(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=1, burst=1)
        for overrides in ([], "", 0, False, [("a", policy)]):
            with self.subTest(overrides=overrides):
                with self.assertRaises(TypeError):
                    TokenBucketLimiter(policy, overrides=overrides)  # type: ignore[arg-type]

    def test_override_values_must_be_policies(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=1, burst=1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy, overrides={"a": None})  # type: ignore[dict-item]

    def test_override_keys_must_be_non_empty_strings(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=1, burst=1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy, overrides={1: policy})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(policy, overrides={"": policy})

    def test_mixed_override_key_types_are_type_errors(self) -> None:
        policy = TokenBucketPolicy(rate_per_s=1, burst=1)
        with self.assertRaises(TypeError):
            TokenBucketLimiter(policy, overrides={"a": policy, 2: policy})  # type: ignore[dict-item]

    def test_policy_for_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            _limiter().policy_for(None)  # type: ignore[arg-type]


class TestParsePolicyRecords(unittest.TestCase):
    def test_parses_records_sorted_by_key(self) -> None:
        parsed = parse_policy_records(
            [
                {"key": "b", "rate_per_s": 2, "burst": 4},
                {"key": "a", "rate_per_s": 0.5, "burst": 1},
            ]
        )
        self.assertEqual(list(parsed), ["a", "b"])
        self.assertEqual(parsed["a"], TokenBucketPolicy(rate_per_s=0.5, burst=1))

    def test_empty_sequence_gives_empty_dict(self) -> None:
        self.assertEqual(parse_policy_records([]), {})

    def test_records_must_be_sequence(self) -> None:
        for records in ("abc", b"abc", None, {"key": "a"}, 3):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    parse_policy_records(records)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        for record in (["a", 1, 1], ("a", 1, 1), "a", None):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    parse_policy_records([record])  # type: ignore[list-item]

    def test_record_must_have_exact_keys(self) -> None:
        bad = [
            {"key": "a", "rate_per_s": 1},
            {"key": "a", "rate_per_s": 1, "burst": 1, "extra": 1},
            {"rate_per_s": 1, "burst": 1},
            {},
        ]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    parse_policy_records([record])

    def test_record_values_are_validated(self) -> None:
        with self.assertRaises(TypeError):
            parse_policy_records([{"key": "a", "rate_per_s": "1", "burst": 1}])
        with self.assertRaises(ValueError):
            parse_policy_records([{"key": "a", "rate_per_s": 1, "burst": 0}])
        with self.assertRaises(TypeError):
            parse_policy_records([{"key": 7, "rate_per_s": 1, "burst": 1}])
        with self.assertRaises(ValueError):
            parse_policy_records([{"key": "", "rate_per_s": 1, "burst": 1}])

    def test_duplicate_keys_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_policy_records(
                [
                    {"key": "a", "rate_per_s": 1, "burst": 1},
                    {"key": "a", "rate_per_s": 2, "burst": 2},
                ]
            )

    def test_error_message_names_record_index_without_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_policy_records(
                [
                    {"key": "a", "rate_per_s": 1, "burst": 1},
                    {"key": "b", "rate_per_s": 1, "burst": -7777},
                ]
            )
        self.assertIn("record 1", str(ctx.exception))
        self.assertNotIn("7777", str(ctx.exception))

    def test_parsed_policies_drive_limiter(self) -> None:
        overrides = parse_policy_records([{"key": "vip", "rate_per_s": 1, "burst": 2}])
        limiter = TokenBucketLimiter(TokenBucketPolicy(rate_per_s=1, burst=1), overrides=overrides)
        self.assertEqual(limiter.peek("vip", now=0), 2.0)
        self.assertEqual(limiter.peek("other", now=0), 1.0)


class TestDeterminism(unittest.TestCase):
    def test_same_sequence_gives_same_results(self) -> None:
        def run() -> list[AcquireResult]:
            limiter = _limiter(rate=1.5, burst=3)
            calls = [("a", 0), ("b", 0), ("a", 0.2), ("a", 1.0), ("b", 2.5), ("a", 2.5)]
            return [limiter.try_acquire(k, now=t) for k, t in calls]

        self.assertEqual(run(), run())

    def test_result_is_independent_of_other_key_activity(self) -> None:
        solo = _limiter(rate=1.0, burst=2)
        busy = _limiter(rate=1.0, burst=2)
        for _ in range(5):
            busy.try_acquire("noise", now=0)
        self.assertEqual(
            solo.try_acquire("a", now=0, cost=2),
            busy.try_acquire("a", now=0, cost=2),
        )


if __name__ == "__main__":
    unittest.main()
