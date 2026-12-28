"""Deterministic tests for repo_ready.d28a_retry_schedule_096."""

from __future__ import annotations

import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_096 import (
    BudgetCheck,
    RetryAttempt,
    RetryPolicy,
    RetryScheduleError,
    check_budget,
    compute_schedule,
    max_retries_within_budget,
    policy_from_mapping,
    resolve_delay,
)


def _policy(**overrides):
    values = {
        "max_attempts": 5,
        "base_delay_s": 1.0,
        "max_delay_s": 10.0,
        "multiplier": 2.0,
        "jitter_ratio": 0.0,
        "total_budget_s": None,
    }
    values.update(overrides)
    return RetryPolicy(**values)


class PolicyValidationTests(unittest.TestCase):
    def test_defaults_applied(self):
        policy = RetryPolicy(max_attempts=3, base_delay_s=1, max_delay_s=4)
        self.assertEqual(policy.multiplier, 2.0)
        self.assertEqual(policy.jitter_ratio, 0.0)
        self.assertIsNone(policy.total_budget_s)

    def test_numeric_fields_normalised_to_float(self):
        policy = RetryPolicy(max_attempts=3, base_delay_s=1, max_delay_s=4, total_budget_s=5)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.max_delay_s, float)
        self.assertIsInstance(policy.total_budget_s, float)

    def test_is_frozen(self):
        policy = _policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.max_attempts = 9  # type: ignore[misc]

    def test_max_attempts_must_be_int(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an int"):
            _policy(max_attempts=3.0)

    def test_max_attempts_rejects_bool(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an int"):
            _policy(max_attempts=True)

    def test_max_attempts_must_be_at_least_one(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be >= 1"):
            _policy(max_attempts=0)

    def test_max_attempts_one_is_allowed(self):
        self.assertEqual(compute_schedule(_policy(max_attempts=1)), ())

    def test_base_delay_must_be_positive(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be > 0.0"):
            _policy(base_delay_s=0)

    def test_base_delay_rejects_negative(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be > 0.0"):
            _policy(base_delay_s=-1.0)

    def test_base_delay_rejects_string(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a number, got str"):
            _policy(base_delay_s="1")

    def test_base_delay_rejects_bool(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a number"):
            _policy(base_delay_s=True)

    def test_max_delay_must_be_positive(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be > 0.0"):
            _policy(max_delay_s=0.0)

    def test_base_delay_may_not_exceed_cap(self):
        with self.assertRaisesRegex(RetryScheduleError, "must not exceed max_delay_s"):
            _policy(base_delay_s=11.0, max_delay_s=10.0)

    def test_base_equal_to_cap_is_allowed(self):
        schedule = compute_schedule(_policy(base_delay_s=10.0, max_delay_s=10.0))
        self.assertTrue(all(item.nominal_delay_s == 10.0 for item in schedule))

    def test_multiplier_must_be_at_least_one(self):
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1.0"):
            _policy(multiplier=0.5)

    def test_multiplier_one_is_allowed_constant_backoff(self):
        schedule = compute_schedule(_policy(multiplier=1.0, max_attempts=4))
        self.assertEqual([item.nominal_delay_s for item in schedule], [1.0, 1.0, 1.0])

    def test_jitter_must_be_non_negative(self):
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be >= 0.0"):
            _policy(jitter_ratio=-0.1)

    def test_jitter_may_not_exceed_one(self):
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be <= 1.0"):
            _policy(jitter_ratio=1.5)

    def test_jitter_of_one_is_allowed(self):
        schedule = compute_schedule(_policy(jitter_ratio=1.0, max_attempts=2))
        self.assertEqual(schedule[0].min_delay_s, 0.0)

    def test_budget_must_be_non_negative(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be >= 0.0"):
            _policy(total_budget_s=-1)

    def test_budget_zero_is_allowed(self):
        self.assertEqual(_policy(total_budget_s=0).total_budget_s, 0.0)

    def test_nan_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be finite"):
            _policy(base_delay_s=math.nan)

    def test_infinity_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be finite"):
            _policy(max_delay_s=math.inf)

    def test_nan_budget_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be finite"):
            _policy(total_budget_s=math.nan)


class PolicyFromMappingTests(unittest.TestCase):
    def test_required_only(self):
        policy = policy_from_mapping({"max_attempts": 3, "base_delay_s": 1, "max_delay_s": 4})
        self.assertEqual(policy.multiplier, 2.0)

    def test_all_fields(self):
        policy = policy_from_mapping(
            {
                "max_attempts": 4,
                "base_delay_s": 0.5,
                "max_delay_s": 8,
                "multiplier": 3,
                "jitter_ratio": 0.25,
                "total_budget_s": 30,
            }
        )
        self.assertEqual(policy.multiplier, 3.0)
        self.assertEqual(policy.jitter_ratio, 0.25)
        self.assertEqual(policy.total_budget_s, 30.0)

    def test_non_mapping_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "policy record must be a mapping, got list"):
            policy_from_mapping([1, 2, 3])

    def test_none_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "got NoneType"):
            policy_from_mapping(None)

    def test_missing_required_field_named(self):
        with self.assertRaisesRegex(RetryScheduleError, "missing policy field\\(s\\): base_delay_s"):
            policy_from_mapping({"max_attempts": 3, "max_delay_s": 4})

    def test_all_missing_fields_listed_in_order(self):
        with self.assertRaisesRegex(
            RetryScheduleError, "missing policy field\\(s\\): max_attempts, base_delay_s, max_delay_s"
        ):
            policy_from_mapping({})

    def test_unknown_field_rejected_and_sorted(self):
        record = {"max_attempts": 3, "base_delay_s": 1, "max_delay_s": 4, "zeta": 1, "alpha": 2}
        with self.assertRaisesRegex(RetryScheduleError, "unknown policy field\\(s\\): alpha, zeta"):
            policy_from_mapping(record)

    def test_non_string_key_reported_as_unknown(self):
        record = {"max_attempts": 3, "base_delay_s": 1, "max_delay_s": 4, 7: "x"}
        with self.assertRaisesRegex(RetryScheduleError, "unknown policy field\\(s\\): 7"):
            policy_from_mapping(record)

    def test_wrong_value_type_propagates_field_name(self):
        record = {"max_attempts": "3", "base_delay_s": 1, "max_delay_s": 4}
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an int, got str"):
            policy_from_mapping(record)

    def test_error_type_is_value_error(self):
        with self.assertRaises(ValueError):
            policy_from_mapping({})


class RetryAttemptValidationTests(unittest.TestCase):
    def test_bounds_must_be_ordered(self):
        with self.assertRaisesRegex(RetryScheduleError, "expected min_delay_s <= nominal_delay_s"):
            RetryAttempt(1, nominal_delay_s=2.0, min_delay_s=3.0, max_delay_s=4.0)

    def test_nominal_must_not_exceed_max(self):
        with self.assertRaisesRegex(RetryScheduleError, "attempt 1"):
            RetryAttempt(1, nominal_delay_s=5.0, min_delay_s=1.0, max_delay_s=4.0)

    def test_attempt_must_be_positive(self):
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be >= 1"):
            RetryAttempt(0, 1.0, 1.0, 1.0)

    def test_negative_delay_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "min_delay_s must be >= 0.0"):
            RetryAttempt(1, nominal_delay_s=0.0, min_delay_s=-1.0, max_delay_s=0.0)

    def test_non_finite_delay_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be finite"):
            RetryAttempt(1, nominal_delay_s=1.0, min_delay_s=1.0, max_delay_s=math.inf)

    def test_zero_length_bounds_allowed(self):
        item = RetryAttempt(1, 2.0, 2.0, 2.0)
        self.assertEqual(item.min_delay_s, item.max_delay_s)


class ComputeScheduleTests(unittest.TestCase):
    def test_pure_exponential_no_jitter(self):
        schedule = compute_schedule(_policy(max_delay_s=100.0))
        self.assertEqual([item.nominal_delay_s for item in schedule], [1.0, 2.0, 4.0, 8.0])
        self.assertEqual([item.attempt for item in schedule], [1, 2, 3, 4])

    def test_no_jitter_bounds_collapse_to_nominal(self):
        for item in compute_schedule(_policy()):
            self.assertEqual(item.min_delay_s, item.nominal_delay_s)
            self.assertEqual(item.max_delay_s, item.nominal_delay_s)

    def test_cap_applies_to_nominal(self):
        schedule = compute_schedule(_policy(max_attempts=7, max_delay_s=5.0))
        self.assertEqual(
            [item.nominal_delay_s for item in schedule], [1.0, 2.0, 4.0, 5.0, 5.0, 5.0]
        )

    def test_jitter_bounds_symmetric_around_nominal(self):
        schedule = compute_schedule(_policy(jitter_ratio=0.5, max_attempts=3, max_delay_s=100.0))
        first, second = schedule
        self.assertEqual((first.min_delay_s, first.max_delay_s), (0.5, 1.5))
        self.assertEqual((second.min_delay_s, second.max_delay_s), (1.0, 3.0))

    def test_jitter_max_clipped_at_cap(self):
        schedule = compute_schedule(
            _policy(jitter_ratio=0.5, max_attempts=4, max_delay_s=5.0)
        )
        third = schedule[2]
        self.assertEqual(third.nominal_delay_s, 4.0)
        self.assertEqual(third.max_delay_s, 5.0)
        self.assertEqual(third.min_delay_s, 2.0)

    def test_capped_retries_still_have_jitter_range_below_cap(self):
        schedule = compute_schedule(_policy(jitter_ratio=0.2, max_attempts=6, max_delay_s=5.0))
        capped = schedule[-1]
        self.assertEqual(capped.nominal_delay_s, 5.0)
        self.assertAlmostEqual(capped.min_delay_s, 4.0)
        self.assertEqual(capped.max_delay_s, 5.0)

    def test_fractional_multiplier(self):
        schedule = compute_schedule(
            _policy(base_delay_s=1.0, multiplier=1.5, max_attempts=4, max_delay_s=100.0)
        )
        self.assertEqual(
            [round(item.nominal_delay_s, 9) for item in schedule], [1.0, 1.5, 2.25]
        )

    def test_single_attempt_has_no_retries(self):
        self.assertEqual(compute_schedule(_policy(max_attempts=1)), ())

    def test_two_attempts_has_one_retry(self):
        schedule = compute_schedule(_policy(max_attempts=2))
        self.assertEqual(len(schedule), 1)
        self.assertEqual(schedule[0].nominal_delay_s, 1.0)

    def test_ordering_is_ascending_by_attempt(self):
        schedule = compute_schedule(_policy(max_attempts=10))
        self.assertEqual([item.attempt for item in schedule], list(range(1, 10)))

    def test_output_is_deterministic(self):
        policy = _policy(jitter_ratio=0.3, max_attempts=8)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_returns_tuple_of_retry_attempts(self):
        schedule = compute_schedule(_policy())
        self.assertIsInstance(schedule, tuple)
        self.assertTrue(all(isinstance(item, RetryAttempt) for item in schedule))

    def test_non_policy_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            compute_schedule({"max_attempts": 2})  # type: ignore[arg-type]

    def test_large_attempt_count_stays_capped_without_overflow(self):
        schedule = compute_schedule(_policy(max_attempts=2000, max_delay_s=3.0))
        self.assertEqual(len(schedule), 1999)
        self.assertEqual(schedule[-1].nominal_delay_s, 3.0)
        self.assertTrue(all(item.max_delay_s <= 3.0 for item in schedule))


class ResolveDelayTests(unittest.TestCase):
    def setUp(self):
        self.item = RetryAttempt(1, nominal_delay_s=2.0, min_delay_s=1.0, max_delay_s=3.0)

    def test_zero_fraction_gives_minimum(self):
        self.assertEqual(resolve_delay(self.item, 0), 1.0)

    def test_one_fraction_gives_maximum(self):
        self.assertEqual(resolve_delay(self.item, 1), 3.0)

    def test_midpoint(self):
        self.assertEqual(resolve_delay(self.item, 0.5), 2.0)

    def test_deterministic(self):
        self.assertEqual(resolve_delay(self.item, 0.25), resolve_delay(self.item, 0.25))

    def test_fraction_below_zero_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be >= 0.0"):
            resolve_delay(self.item, -0.1)

    def test_fraction_above_one_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be <= 1.0"):
            resolve_delay(self.item, 1.01)

    def test_fraction_bool_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be a number"):
            resolve_delay(self.item, True)

    def test_fraction_nan_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be finite"):
            resolve_delay(self.item, math.nan)

    def test_non_attempt_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be a RetryAttempt, got float"):
            resolve_delay(1.0, 0.5)  # type: ignore[arg-type]


class CheckBudgetTests(unittest.TestCase):
    def setUp(self):
        self.schedule = compute_schedule(_policy(max_attempts=4, jitter_ratio=0.5, max_delay_s=100.0))
        # nominal 1, 2, 4 ; min 0.5, 1, 2 ; max 1.5, 3, 6
        # totals: min 3.5, max 10.5

    def test_totals(self):
        result = check_budget(self.schedule, None)
        self.assertIsInstance(result, BudgetCheck)
        self.assertEqual(result.total_min_s, 3.5)
        self.assertEqual(result.total_max_s, 10.5)
        self.assertEqual(result.retries, 3)
        self.assertIsNone(result.total_budget_s)
        self.assertTrue(result.within_budget)

    def test_exact_worst_case_fits(self):
        result = check_budget(self.schedule, 10.5)
        self.assertTrue(result.within_budget)

    def test_just_below_worst_case_fails_even_if_best_case_fits(self):
        result = check_budget(self.schedule, 10.4)
        self.assertFalse(result.within_budget)
        self.assertLessEqual(result.total_min_s, 10.4)

    def test_generous_budget(self):
        self.assertTrue(check_budget(self.schedule, 1000).within_budget)

    def test_empty_schedule_fits_any_budget(self):
        result = check_budget((), 0)
        self.assertEqual(result.total_min_s, 0.0)
        self.assertEqual(result.total_max_s, 0.0)
        self.assertEqual(result.retries, 0)
        self.assertTrue(result.within_budget)

    def test_empty_schedule_no_budget(self):
        self.assertTrue(check_budget([], None).within_budget)

    def test_zero_budget_with_retries_fails(self):
        self.assertFalse(check_budget(self.schedule, 0).within_budget)

    def test_negative_budget_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be >= 0.0"):
            check_budget(self.schedule, -1)

    def test_bool_budget_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be a number"):
            check_budget(self.schedule, True)

    def test_string_schedule_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a sequence"):
            check_budget("abc", None)

    def test_non_sequence_schedule_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a sequence"):
            check_budget(42, None)  # type: ignore[arg-type]

    def test_non_attempt_record_rejected(self):
        bad = [self.schedule[0], {"attempt": 2}]
        with self.assertRaisesRegex(RetryScheduleError, "schedule\\[1\\] must be a RetryAttempt, got dict"):
            check_budget(bad, None)

    def test_out_of_order_records_rejected(self):
        bad = [self.schedule[1], self.schedule[0]]
        with self.assertRaisesRegex(RetryScheduleError, "schedule\\[0\\] has attempt 2, expected 1"):
            check_budget(bad, None)

    def test_gap_in_attempts_rejected(self):
        bad = [self.schedule[0], self.schedule[2]]
        with self.assertRaisesRegex(RetryScheduleError, "schedule\\[1\\] has attempt 3, expected 2"):
            check_budget(bad, None)

    def test_duplicate_attempts_rejected(self):
        bad = [self.schedule[0], self.schedule[0]]
        with self.assertRaisesRegex(RetryScheduleError, "expected 2"):
            check_budget(bad, None)

    def test_list_input_accepted(self):
        self.assertEqual(check_budget(list(self.schedule), None).retries, 3)


class MaxRetriesWithinBudgetTests(unittest.TestCase):
    def setUp(self):
        # no jitter: retries 1, 2, 4, 8, 10 (cap 10, max_attempts 7 -> 6 retries: 1,2,4,8,10,10)
        self.policy = _policy(max_attempts=7, max_delay_s=10.0)

    def test_budget_fits_all_retries(self):
        self.assertEqual(max_retries_within_budget(self.policy, 1000), 6)

    def test_budget_fits_exact_prefix(self):
        self.assertEqual(max_retries_within_budget(self.policy, 15), 4)

    def test_budget_exact_total_includes_last(self):
        self.assertEqual(max_retries_within_budget(self.policy, 1 + 2 + 4 + 8), 4)

    def test_budget_one_short_of_prefix(self):
        self.assertEqual(max_retries_within_budget(self.policy, 14.999), 3)

    def test_zero_budget_gives_zero(self):
        self.assertEqual(max_retries_within_budget(self.policy, 0), 0)

    def test_budget_below_first_delay_gives_zero(self):
        self.assertEqual(max_retries_within_budget(self.policy, 0.5), 0)

    def test_single_attempt_policy_gives_zero(self):
        self.assertEqual(max_retries_within_budget(_policy(max_attempts=1), 100), 0)

    def test_prefix_uses_worst_case_jitter(self):
        policy = _policy(max_attempts=4, jitter_ratio=0.5, max_delay_s=100.0)
        # worst-case maxima: 1.5, 3, 6
        self.assertEqual(max_retries_within_budget(policy, 4.5), 2)
        self.assertEqual(max_retries_within_budget(policy, 4.4), 1)

    def test_result_consistent_with_check_budget(self):
        policy = _policy(max_attempts=9, jitter_ratio=0.1, max_delay_s=7.0)
        for budget in (0, 1, 2.5, 5, 9.9, 20, 60.5):
            count = max_retries_within_budget(policy, budget)
            schedule = compute_schedule(policy)
            self.assertTrue(check_budget(schedule[:count], budget).within_budget)
            if count < len(schedule):
                self.assertFalse(check_budget(schedule[: count + 1], budget).within_budget)

    def test_negative_budget_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be >= 0.0"):
            max_retries_within_budget(self.policy, -1)

    def test_non_policy_rejected(self):
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy"):
            max_retries_within_budget(None, 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
