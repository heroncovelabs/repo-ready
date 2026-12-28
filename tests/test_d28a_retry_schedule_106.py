"""Deterministic unit tests for repo_ready.d28a_retry_schedule_106."""

import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_106 import (
    BudgetCheck,
    RetryAttempt,
    RetryPolicy,
    RetryScheduleError,
    apply_jitter,
    build_schedule,
    check_budget,
    compute_nominal_delay,
    jitter_bounds,
    policy_from_mapping,
    truncate_to_budget,
)


def _attempts(*delays: float) -> tuple[RetryAttempt, ...]:
    """Schedule with zero jitter where nominal == min == max for each retry."""
    return tuple(
        RetryAttempt(retry_index=i + 1, nominal_delay_s=d, min_delay_s=d, max_delay_s=d)
        for i, d in enumerate(delays)
    )


class TestPolicyDefaults(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetryPolicy()
        self.assertEqual(policy.base_delay_s, 1.0)
        self.assertEqual(policy.multiplier, 2.0)
        self.assertEqual(policy.max_delay_s, 60.0)
        self.assertEqual(policy.max_retries, 5)
        self.assertEqual(policy.jitter_ratio, 0.0)

    def test_int_inputs_normalised_to_float(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=10, max_retries=3)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.max_delay_s, float)
        self.assertEqual(policy, RetryPolicy(1.0, 2.0, 10.0, 3, 0.0))

    def test_policy_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RetryPolicy().max_retries = 9  # type: ignore[misc]


class TestPolicyValidation(unittest.TestCase):
    def assertRejects(self, message: str, **kwargs: object) -> None:
        with self.assertRaisesRegex(RetryScheduleError, message):
            RetryPolicy(**kwargs)  # type: ignore[arg-type]

    def test_base_delay_must_be_positive(self) -> None:
        self.assertRejects("base_delay_s must be > 0", base_delay_s=0)

    def test_base_delay_must_not_be_negative(self) -> None:
        self.assertRejects("base_delay_s must be > 0", base_delay_s=-1.5)

    def test_multiplier_must_be_at_least_one(self) -> None:
        self.assertRejects("multiplier must be >= 1", multiplier=0.99)

    def test_multiplier_of_exactly_one_is_allowed(self) -> None:
        self.assertEqual(RetryPolicy(multiplier=1.0).multiplier, 1.0)

    def test_max_delay_must_be_positive(self) -> None:
        self.assertRejects("max_delay_s must be > 0", max_delay_s=0)

    def test_base_must_not_exceed_cap(self) -> None:
        self.assertRejects("must not exceed max_delay_s", base_delay_s=5, max_delay_s=4)

    def test_base_equal_to_cap_is_allowed(self) -> None:
        self.assertEqual(RetryPolicy(base_delay_s=4, max_delay_s=4).max_delay_s, 4.0)

    def test_negative_retries_rejected(self) -> None:
        self.assertRejects("max_retries must be >= 0", max_retries=-1)

    def test_zero_retries_allowed(self) -> None:
        self.assertEqual(RetryPolicy(max_retries=0).max_retries, 0)

    def test_jitter_above_one_rejected(self) -> None:
        self.assertRejects("jitter_ratio must be within", jitter_ratio=1.01)

    def test_negative_jitter_rejected(self) -> None:
        self.assertRejects("jitter_ratio must be within", jitter_ratio=-0.1)

    def test_jitter_bounds_inclusive(self) -> None:
        self.assertEqual(RetryPolicy(jitter_ratio=0.0).jitter_ratio, 0.0)
        self.assertEqual(RetryPolicy(jitter_ratio=1.0).jitter_ratio, 1.0)

    def test_bool_rejected_for_numeric_fields(self) -> None:
        self.assertRejects("base_delay_s must be a real number, got bool", base_delay_s=True)
        self.assertRejects("multiplier must be a real number, got bool", multiplier=False)
        self.assertRejects("jitter_ratio must be a real number, got bool", jitter_ratio=True)

    def test_bool_rejected_for_retries(self) -> None:
        self.assertRejects("max_retries must be an integer, got bool", max_retries=True)

    def test_float_retries_rejected(self) -> None:
        self.assertRejects("max_retries must be an integer, got float", max_retries=2.0)

    def test_string_values_rejected(self) -> None:
        self.assertRejects("base_delay_s must be a real number, got str", base_delay_s="1")

    def test_none_rejected(self) -> None:
        self.assertRejects("max_delay_s must be a real number, got NoneType", max_delay_s=None)

    def test_non_finite_values_rejected(self) -> None:
        self.assertRejects("base_delay_s must be finite", base_delay_s=float("nan"))
        self.assertRejects("max_delay_s must be finite", max_delay_s=float("inf"))
        self.assertRejects("multiplier must be finite", multiplier=float("-inf"))
        self.assertRejects("jitter_ratio must be finite", jitter_ratio=float("nan"))


class TestPolicyFromMapping(unittest.TestCase):
    def test_full_record(self) -> None:
        policy = policy_from_mapping(
            {
                "base_delay_s": 0.5,
                "multiplier": 3,
                "max_delay_s": 8,
                "max_retries": 4,
                "jitter_ratio": 0.25,
            }
        )
        self.assertEqual(policy, RetryPolicy(0.5, 3.0, 8.0, 4, 0.25))

    def test_empty_record_uses_defaults(self) -> None:
        self.assertEqual(policy_from_mapping({}), RetryPolicy())

    def test_unknown_keys_rejected_sorted(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unknown policy keys: extra, zeta"):
            policy_from_mapping({"zeta": 1, "extra": 2})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be a mapping, got list"):
            policy_from_mapping([("base_delay_s", 1)])  # type: ignore[arg-type]

    def test_invalid_value_in_record_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be an integer"):
            policy_from_mapping({"max_retries": "3"})

    def test_record_validation_runs_policy_rules(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must not exceed max_delay_s"):
            policy_from_mapping({"base_delay_s": 10, "max_delay_s": 1})


class TestNominalDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=100, max_retries=4)
        self.assertEqual(
            [compute_nominal_delay(policy, i) for i in range(1, 5)], [1.0, 2.0, 4.0, 8.0]
        )

    def test_cap_applied(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=10, max_delay_s=50)
        self.assertEqual(compute_nominal_delay(policy, 1), 1.0)
        self.assertEqual(compute_nominal_delay(policy, 2), 10.0)
        self.assertEqual(compute_nominal_delay(policy, 3), 50.0)
        self.assertEqual(compute_nominal_delay(policy, 4), 50.0)

    def test_multiplier_one_is_constant(self) -> None:
        policy = RetryPolicy(base_delay_s=2, multiplier=1, max_delay_s=10)
        self.assertEqual({compute_nominal_delay(policy, i) for i in range(1, 20)}, {2.0})

    def test_large_index_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=1e300, max_delay_s=5)
        self.assertEqual(compute_nominal_delay(policy, 10_000), 5.0)

    def test_index_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "retry_index must be >= 1, got 0"):
            compute_nominal_delay(RetryPolicy(), 0)

    def test_negative_index_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "retry_index must be >= 1"):
            compute_nominal_delay(RetryPolicy(), -3)

    def test_bool_index_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "retry_index must be an integer"):
            compute_nominal_delay(RetryPolicy(), True)

    def test_non_policy_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            compute_nominal_delay({"base_delay_s": 1}, 1)  # type: ignore[arg-type]


class TestJitter(unittest.TestCase):
    def test_bounds_symmetric(self) -> None:
        self.assertEqual(jitter_bounds(10.0, 0.2), (8.0, 12.0))

    def test_zero_jitter_collapses_bounds(self) -> None:
        self.assertEqual(jitter_bounds(3.0, 0.0), (3.0, 3.0))

    def test_full_jitter_bounds(self) -> None:
        self.assertEqual(jitter_bounds(4.0, 1.0), (0.0, 8.0))

    def test_zero_nominal_allowed(self) -> None:
        self.assertEqual(jitter_bounds(0.0, 0.5), (0.0, 0.0))

    def test_negative_nominal_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "nominal_delay_s must be >= 0"):
            jitter_bounds(-1.0, 0.1)

    def test_nan_nominal_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "nominal_delay_s must be finite"):
            jitter_bounds(float("nan"), 0.1)

    def test_ratio_out_of_range_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be within"):
            jitter_bounds(1.0, 2.0)

    def test_bool_ratio_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be a real number"):
            jitter_bounds(1.0, True)

    def test_apply_jitter_endpoints_and_midpoint(self) -> None:
        self.assertEqual(apply_jitter(10.0, 0.2, 0.0), 8.0)
        self.assertEqual(apply_jitter(10.0, 0.2, 0.5), 10.0)
        self.assertEqual(apply_jitter(10.0, 0.2, 1.0), 12.0)

    def test_apply_jitter_is_deterministic(self) -> None:
        results = {apply_jitter(7.0, 0.3, 0.37) for _ in range(5)}
        self.assertEqual(len(results), 1)

    def test_apply_jitter_stays_within_bounds(self) -> None:
        low, high = jitter_bounds(6.0, 0.5)
        for step in range(11):
            value = apply_jitter(6.0, 0.5, step / 10)
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_unit_below_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be within"):
            apply_jitter(1.0, 0.1, -0.01)

    def test_unit_above_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be within"):
            apply_jitter(1.0, 0.1, 1.01)

    def test_unit_nan_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be finite"):
            apply_jitter(1.0, 0.1, float("nan"))


class TestBuildSchedule(unittest.TestCase):
    def test_happy_path_no_jitter(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, multiplier=2, max_delay_s=4, max_retries=5)
        schedule = build_schedule(policy)
        self.assertEqual(
            [a.nominal_delay_s for a in schedule], [0.5, 1.0, 2.0, 4.0, 4.0]
        )
        for attempt in schedule:
            self.assertEqual(attempt.min_delay_s, attempt.nominal_delay_s)
            self.assertEqual(attempt.max_delay_s, attempt.nominal_delay_s)

    def test_happy_path_with_jitter(self) -> None:
        policy = RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=10, max_retries=3, jitter_ratio=0.1)
        schedule = build_schedule(policy)
        self.assertEqual(schedule[1], RetryAttempt(2, 2.0, 1.8, 2.2))

    def test_ordering_is_ascending_and_one_based(self) -> None:
        schedule = build_schedule(RetryPolicy(max_retries=6))
        self.assertEqual([a.retry_index for a in schedule], [1, 2, 3, 4, 5, 6])

    def test_zero_retries_gives_empty_tuple(self) -> None:
        self.assertEqual(build_schedule(RetryPolicy(max_retries=0)), ())

    def test_build_is_repeatable(self) -> None:
        policy = RetryPolicy(jitter_ratio=0.3, max_retries=8)
        self.assertEqual(build_schedule(policy), build_schedule(policy))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(build_schedule(RetryPolicy(max_retries=2)), tuple)

    def test_non_policy_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got NoneType"):
            build_schedule(None)  # type: ignore[arg-type]


class TestBudgetCheck(unittest.TestCase):
    def test_fits_exactly_at_budget(self) -> None:
        result = check_budget(_attempts(1.0, 2.0), 3.0)
        self.assertEqual(result, BudgetCheck(3.0, 3.0, 3.0, True, True))

    def test_nominal_fits_but_worst_case_does_not(self) -> None:
        schedule = (
            RetryAttempt(1, 1.0, 0.5, 1.5),
            RetryAttempt(2, 2.0, 1.5, 2.5),
        )
        result = check_budget(schedule, 3.5)
        self.assertTrue(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)
        self.assertEqual(result.nominal_total_s, 3.0)
        self.assertEqual(result.worst_case_total_s, 4.0)

    def test_nothing_fits(self) -> None:
        result = check_budget(_attempts(5.0), 1.0)
        self.assertFalse(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_empty_schedule_fits_zero_budget(self) -> None:
        result = check_budget((), 0.0)
        self.assertEqual(result, BudgetCheck(0.0, 0.0, 0.0, True, True))

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            check_budget((), -1.0)

    def test_nan_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be finite"):
            check_budget((), float("nan"))

    def test_bool_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be a real number, got bool"):
            check_budget((), True)

    def test_schedule_must_be_tuple(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a tuple, got list"):
            check_budget([], 1.0)  # type: ignore[arg-type]

    def test_schedule_items_must_be_attempts(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule item 0 must be a RetryAttempt, got float"):
            check_budget((1.0,), 1.0)  # type: ignore[arg-type]

    def test_schedule_must_be_ordered_from_one(self) -> None:
        bad = (RetryAttempt(2, 1.0, 1.0, 1.0),)
        with self.assertRaisesRegex(RetryScheduleError, "must be ordered 1..n"):
            check_budget(bad, 5.0)


class TestTruncateToBudget(unittest.TestCase):
    def test_keeps_prefix_that_fits(self) -> None:
        schedule = _attempts(1.0, 2.0, 4.0, 8.0)
        self.assertEqual(truncate_to_budget(schedule, 7.0), schedule[:3])

    def test_exact_fit_keeps_all(self) -> None:
        schedule = _attempts(1.0, 2.0)
        self.assertEqual(truncate_to_budget(schedule, 3.0), schedule)

    def test_stops_at_first_overflow_even_if_later_would_fit(self) -> None:
        schedule = _attempts(5.0, 10.0, 1.0)
        self.assertEqual(truncate_to_budget(schedule, 6.0), schedule[:1])

    def test_zero_budget_keeps_nothing_when_delays_positive(self) -> None:
        self.assertEqual(truncate_to_budget(_attempts(1.0), 0.0), ())

    def test_empty_schedule(self) -> None:
        self.assertEqual(truncate_to_budget((), 10.0), ())

    def test_uses_worst_case_bounds(self) -> None:
        schedule = (RetryAttempt(1, 1.0, 0.5, 2.0),)
        self.assertEqual(truncate_to_budget(schedule, 1.9), ())
        self.assertEqual(truncate_to_budget(schedule, 2.0), schedule)

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            truncate_to_budget((), -0.5)

    def test_invalid_schedule_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a tuple"):
            truncate_to_budget(None, 1.0)  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_policy_to_budgeted_schedule(self) -> None:
        policy = policy_from_mapping(
            {"base_delay_s": 1, "multiplier": 2, "max_delay_s": 8, "max_retries": 6}
        )
        schedule = build_schedule(policy)
        self.assertEqual(
            [a.nominal_delay_s for a in schedule], [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]
        )
        kept = truncate_to_budget(schedule, 15.0)
        self.assertEqual([a.retry_index for a in kept], [1, 2, 3, 4])
        self.assertTrue(check_budget(kept, 15.0).fits_worst_case)
        self.assertFalse(check_budget(schedule, 15.0).fits_nominal)


if __name__ == "__main__":
    unittest.main()
