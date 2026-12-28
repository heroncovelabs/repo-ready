import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_086 import (
    BudgetCheck,
    RetryAttempt,
    RetryPolicy,
    RetrySpecError,
    build_schedule,
    check_budget,
    jitter_bounds,
    jittered_delay,
    policy_from_mapping,
    raw_delay,
)


def policy(**overrides) -> RetryPolicy:
    params = dict(base_delay=1.0, max_delay=10.0, max_attempts=5, multiplier=2.0, jitter=0.0)
    params.update(overrides)
    return RetryPolicy(**params)


class TestRawDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        p = policy(max_delay=1000.0)
        self.assertEqual([raw_delay(p, i) for i in range(1, 5)], [1.0, 2.0, 4.0, 8.0])

    def test_cap_applies(self) -> None:
        p = policy(max_delay=5.0)
        self.assertEqual(raw_delay(p, 3), 4.0)
        self.assertEqual(raw_delay(p, 4), 5.0)
        self.assertEqual(raw_delay(p, 50), 5.0)

    def test_multiplier_one_is_constant(self) -> None:
        p = policy(multiplier=1.0)
        self.assertEqual({raw_delay(p, i) for i in range(1, 10)}, {1.0})

    def test_zero_base_delay(self) -> None:
        p = policy(base_delay=0.0)
        self.assertEqual(raw_delay(p, 7), 0.0)

    def test_huge_index_overflow_returns_cap(self) -> None:
        p = policy(multiplier=10.0, max_delay=3.0)
        self.assertEqual(raw_delay(p, 10_000), 3.0)

    def test_index_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "index must be >= 1"):
            raw_delay(policy(), 0)

    def test_negative_index_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "index must be >= 1"):
            raw_delay(policy(), -2)

    def test_bool_index_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "index must be an int"):
            raw_delay(policy(), True)

    def test_float_index_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "index must be an int"):
            raw_delay(policy(), 2.0)


class TestJitter(unittest.TestCase):
    def test_zero_jitter_collapses_bounds(self) -> None:
        self.assertEqual(jitter_bounds(policy(), 4.0), (4.0, 4.0))

    def test_symmetric_bounds(self) -> None:
        p = policy(jitter=0.25, max_delay=100.0)
        self.assertEqual(jitter_bounds(p, 4.0), (3.0, 5.0))

    def test_high_bound_capped_at_max_delay(self) -> None:
        p = policy(jitter=0.5, max_delay=10.0)
        self.assertEqual(jitter_bounds(p, 10.0), (5.0, 10.0))

    def test_nominal_above_cap_is_clamped_low_bound(self) -> None:
        p = policy(jitter=0.5, max_delay=10.0)
        low, high = jitter_bounds(p, 40.0)
        self.assertLessEqual(low, high)
        self.assertEqual(high, 10.0)

    def test_full_jitter_low_bound_zero(self) -> None:
        p = policy(jitter=1.0, max_delay=100.0)
        self.assertEqual(jitter_bounds(p, 4.0), (0.0, 8.0))

    def test_negative_nominal_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "nominal must be >= 0"):
            jitter_bounds(policy(), -1.0)

    def test_nan_nominal_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "nominal must be finite"):
            jitter_bounds(policy(), math.nan)

    def test_jittered_delay_endpoints_and_midpoint(self) -> None:
        p = policy(jitter=0.5, max_delay=100.0)
        self.assertEqual(jittered_delay(p, 4.0, 0.0), 2.0)
        self.assertEqual(jittered_delay(p, 4.0, 1.0), 6.0)
        self.assertEqual(jittered_delay(p, 4.0, 0.5), 4.0)

    def test_jittered_delay_is_deterministic(self) -> None:
        p = policy(jitter=0.3, max_delay=100.0)
        self.assertEqual(jittered_delay(p, 4.0, 0.25), jittered_delay(p, 4.0, 0.25))

    def test_position_out_of_range_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "position must be within"):
            jittered_delay(policy(), 1.0, 1.5)

    def test_position_bool_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "position must be a real number"):
            jittered_delay(policy(), 1.0, True)


class TestBuildSchedule(unittest.TestCase):
    def test_ordered_entries_with_start_offsets(self) -> None:
        schedule = build_schedule(policy(max_attempts=4, max_delay=100.0))
        self.assertEqual([a.index for a in schedule], [1, 2, 3, 4])
        self.assertEqual([a.nominal for a in schedule], [1.0, 2.0, 4.0, 8.0])
        self.assertEqual([a.start for a in schedule], [0.0, 1.0, 3.0, 7.0])
        self.assertTrue(all(isinstance(a, RetryAttempt) for a in schedule))

    def test_schedule_is_deterministic(self) -> None:
        p = policy(jitter=0.2)
        self.assertEqual(build_schedule(p), build_schedule(p))

    def test_zero_attempts_gives_empty_tuple(self) -> None:
        self.assertEqual(build_schedule(policy(max_attempts=0)), ())

    def test_single_attempt(self) -> None:
        schedule = build_schedule(policy(max_attempts=1))
        self.assertEqual(len(schedule), 1)
        self.assertEqual(schedule[0].start, 0.0)

    def test_jitter_bounds_recorded_per_attempt(self) -> None:
        schedule = build_schedule(policy(max_attempts=2, jitter=0.5, max_delay=100.0))
        self.assertEqual((schedule[1].low, schedule[1].high), (1.0, 3.0))

    def test_capped_entries_repeat_cap(self) -> None:
        schedule = build_schedule(policy(max_attempts=6, max_delay=4.0))
        self.assertEqual([a.nominal for a in schedule], [1.0, 2.0, 4.0, 4.0, 4.0, 4.0])

    def test_attempts_are_immutable(self) -> None:
        attempt = build_schedule(policy(max_attempts=1))[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            attempt.nominal = 9.0  # type: ignore[misc]


class TestBudget(unittest.TestCase):
    def test_within_budget(self) -> None:
        result = check_budget(policy(max_attempts=3, max_delay=100.0), budget=7.0)
        self.assertIsInstance(result, BudgetCheck)
        self.assertEqual(result.total_low, 7.0)
        self.assertEqual(result.total_high, 7.0)
        self.assertTrue(result.within_budget)

    def test_exact_boundary_is_within(self) -> None:
        self.assertTrue(check_budget(policy(max_attempts=3, max_delay=100.0), 7.0).within_budget)

    def test_just_below_boundary_is_outside(self) -> None:
        self.assertFalse(check_budget(policy(max_attempts=3, max_delay=100.0), 6.999).within_budget)

    def test_worst_case_jitter_decides(self) -> None:
        p = policy(max_attempts=2, jitter=0.5, max_delay=100.0)  # nominal 1+2, high 1.5+3=4.5
        result = check_budget(p, budget=4.0)
        self.assertEqual(result.total_low, 1.5)
        self.assertEqual(result.total_high, 4.5)
        self.assertFalse(result.within_budget)

    def test_budget_defaults_to_policy_field(self) -> None:
        p = policy(max_attempts=3, max_delay=100.0, total_budget=7.0)
        self.assertTrue(check_budget(p).within_budget)

    def test_explicit_budget_overrides_policy_field(self) -> None:
        p = policy(max_attempts=3, max_delay=100.0, total_budget=1.0)
        self.assertTrue(check_budget(p, budget=100.0).within_budget)

    def test_zero_attempts_always_fit_zero_budget(self) -> None:
        self.assertTrue(check_budget(policy(max_attempts=0), budget=0.0).within_budget)

    def test_zero_budget_rejects_any_delay(self) -> None:
        self.assertFalse(check_budget(policy(max_attempts=1), budget=0.0).within_budget)

    def test_missing_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "no budget given"):
            check_budget(policy())

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "budget must be >= 0"):
            check_budget(policy(), budget=-1.0)

    def test_infinite_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "budget must be finite"):
            check_budget(policy(), budget=math.inf)

    def test_string_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "budget must be a real number"):
            check_budget(policy(), budget="5")  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        p = RetryPolicy(base_delay=0.5, max_delay=2.0, max_attempts=3)
        self.assertEqual(p.multiplier, 2.0)
        self.assertEqual(p.jitter, 0.0)
        self.assertIsNone(p.total_budget)

    def test_base_equal_to_max_allowed(self) -> None:
        self.assertEqual(raw_delay(policy(base_delay=3.0, max_delay=3.0), 9), 3.0)

    def test_base_above_max_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "must not exceed max_delay"):
            policy(base_delay=11.0, max_delay=10.0)

    def test_negative_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "base_delay must be >= 0"):
            policy(base_delay=-0.1)

    def test_negative_max_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "max_delay must be >= 0"):
            policy(base_delay=0.0, max_delay=-1.0)

    def test_nan_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "base_delay must be finite"):
            policy(base_delay=math.nan)

    def test_bool_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "base_delay must be a real number"):
            policy(base_delay=True)

    def test_string_max_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "max_delay must be a real number"):
            policy(max_delay="10")

    def test_float_max_attempts_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "max_attempts must be an int"):
            policy(max_attempts=2.0)

    def test_bool_max_attempts_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "max_attempts must be an int"):
            policy(max_attempts=True)

    def test_negative_max_attempts_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "max_attempts must be >= 0"):
            policy(max_attempts=-1)

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "multiplier must be >= 1"):
            policy(multiplier=0.5)

    def test_infinite_multiplier_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "multiplier must be finite"):
            policy(multiplier=math.inf)

    def test_jitter_above_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "jitter must be within"):
            policy(jitter=1.01)

    def test_negative_jitter_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "jitter must be within"):
            policy(jitter=-0.01)

    def test_jitter_boundaries_allowed(self) -> None:
        self.assertEqual(policy(jitter=0.0).jitter, 0.0)
        self.assertEqual(policy(jitter=1.0).jitter, 1.0)

    def test_negative_total_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "total_budget must be >= 0"):
            policy(total_budget=-1.0)

    def test_none_total_budget_allowed(self) -> None:
        self.assertIsNone(policy(total_budget=None).total_budget)


class TestPolicyFromMapping(unittest.TestCase):
    def test_required_keys_only(self) -> None:
        p = policy_from_mapping({"base_delay": 1, "max_delay": 8, "max_attempts": 3})
        self.assertEqual(build_schedule(p)[-1].nominal, 4.0)

    def test_all_keys(self) -> None:
        p = policy_from_mapping(
            {
                "base_delay": 1,
                "max_delay": 8,
                "max_attempts": 3,
                "multiplier": 3,
                "jitter": 0.1,
                "total_budget": 20,
            }
        )
        self.assertEqual(p.multiplier, 3)
        self.assertEqual(p.total_budget, 20)

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "unknown record keys: retries"):
            policy_from_mapping({"base_delay": 1, "max_delay": 8, "max_attempts": 3, "retries": 2})

    def test_missing_required_key_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "missing record keys: max_attempts"):
            policy_from_mapping({"base_delay": 1, "max_delay": 8})

    def test_empty_record_lists_all_missing(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "base_delay, max_delay, max_attempts"):
            policy_from_mapping({})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "record must be a mapping"):
            policy_from_mapping([("base_delay", 1)])  # type: ignore[arg-type]

    def test_invalid_value_propagates_as_spec_error(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "jitter must be within"):
            policy_from_mapping({"base_delay": 1, "max_delay": 8, "max_attempts": 3, "jitter": 2})

    def test_non_string_key_reported_as_unknown(self) -> None:
        with self.assertRaisesRegex(RetrySpecError, "unknown record keys: 7"):
            policy_from_mapping({"base_delay": 1, "max_delay": 8, "max_attempts": 3, 7: 1})


if __name__ == "__main__":
    unittest.main()
