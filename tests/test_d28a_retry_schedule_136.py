import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_136 import (
    BudgetCheck,
    RetryDelay,
    RetryPolicy,
    RetryScheduleError,
    build_schedule,
    check_budget,
    pick_jittered_delay,
    policy_from_mapping,
)


def _policy(**overrides: object) -> RetryPolicy:
    kwargs: dict[str, object] = {
        "base_delay_s": 1.0,
        "max_delay_s": 10.0,
        "max_attempts": 4,
        "multiplier": 2.0,
        "jitter_ratio": 0.0,
        "total_budget_s": None,
    }
    kwargs.update(overrides)
    return RetryPolicy(**kwargs)  # type: ignore[arg-type]


class TestRetryPolicyHappyPath(unittest.TestCase):
    def test_defaults_for_multiplier_jitter_and_budget(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, max_delay_s=4.0, max_attempts=3)
        self.assertEqual(policy.multiplier, 2.0)
        self.assertEqual(policy.jitter_ratio, 0.0)
        self.assertIsNone(policy.total_budget_s)

    def test_integer_inputs_are_normalised_to_float(self) -> None:
        policy = _policy(base_delay_s=1, max_delay_s=10, multiplier=2, total_budget_s=5)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.max_delay_s, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.total_budget_s, float)
        self.assertEqual(policy, _policy(base_delay_s=1.0, max_delay_s=10.0, multiplier=2.0, total_budget_s=5.0))

    def test_policy_is_frozen(self) -> None:
        policy = _policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.max_attempts = 9  # type: ignore[misc]


class TestRetryPolicyValidation(unittest.TestCase):
    def test_base_delay_must_be_positive(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be > 0"):
            _policy(base_delay_s=0)
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be > 0"):
            _policy(base_delay_s=-1.0)

    def test_multiplier_must_be_at_least_one(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1"):
            _policy(multiplier=0.5)

    def test_multiplier_of_exactly_one_is_allowed(self) -> None:
        self.assertEqual(_policy(multiplier=1.0).multiplier, 1.0)

    def test_cap_must_not_be_below_base(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s .* must be >= base_delay_s"):
            _policy(base_delay_s=2.0, max_delay_s=1.0)

    def test_cap_equal_to_base_is_allowed(self) -> None:
        self.assertEqual(_policy(base_delay_s=2.0, max_delay_s=2.0).max_delay_s, 2.0)

    def test_jitter_must_be_in_half_open_unit_interval(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"jitter_ratio must be in \[0, 1\)"):
            _policy(jitter_ratio=-0.1)
        with self.assertRaisesRegex(RetryScheduleError, r"jitter_ratio must be in \[0, 1\)"):
            _policy(jitter_ratio=1.0)

    def test_zero_jitter_is_allowed(self) -> None:
        self.assertEqual(_policy(jitter_ratio=0).jitter_ratio, 0.0)

    def test_negative_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be >= 0"):
            _policy(total_budget_s=-1)

    def test_zero_budget_is_allowed(self) -> None:
        self.assertEqual(_policy(total_budget_s=0).total_budget_s, 0.0)

    def test_negative_attempts_are_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be >= 0"):
            _policy(max_attempts=-1)

    def test_zero_attempts_is_allowed(self) -> None:
        self.assertEqual(_policy(max_attempts=0).max_attempts, 0)

    def test_attempts_must_be_int_not_float_or_bool(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer, got float"):
            _policy(max_attempts=2.0)
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer, got bool"):
            _policy(max_attempts=True)

    def test_string_numeric_fields_are_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a real number, got str"):
            _policy(base_delay_s="1")

    def test_bool_numeric_fields_are_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be a real number, got bool"):
            _policy(multiplier=True)

    def test_none_for_required_number_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be a real number, got NoneType"):
            _policy(max_delay_s=None)

    def test_non_finite_values_are_rejected(self) -> None:
        for name in ("base_delay_s", "max_delay_s", "multiplier", "jitter_ratio", "total_budget_s"):
            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=name, value=bad):
                    with self.assertRaisesRegex(RetryScheduleError, f"{name} must be finite"):
                        _policy(**{name: bad})

    def test_retry_schedule_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class TestBuildSchedule(unittest.TestCase):
    def test_exponential_growth_without_cap(self) -> None:
        schedule = build_schedule(_policy(max_delay_s=1000.0, max_attempts=4))
        self.assertEqual([d.nominal_s for d in schedule], [1.0, 2.0, 4.0, 8.0])

    def test_attempts_are_one_based_and_ordered(self) -> None:
        schedule = build_schedule(_policy(max_attempts=5))
        self.assertEqual([d.attempt for d in schedule], [1, 2, 3, 4, 5])

    def test_cap_applies_to_every_later_attempt(self) -> None:
        schedule = build_schedule(_policy(max_delay_s=5.0, max_attempts=6))
        self.assertEqual([d.nominal_s for d in schedule], [1.0, 2.0, 4.0, 5.0, 5.0, 5.0])

    def test_multiplier_one_gives_constant_delays(self) -> None:
        schedule = build_schedule(_policy(multiplier=1.0, base_delay_s=3.0, max_delay_s=3.0, max_attempts=3))
        self.assertEqual([d.nominal_s for d in schedule], [3.0, 3.0, 3.0])

    def test_fractional_multiplier(self) -> None:
        schedule = build_schedule(_policy(multiplier=1.5, base_delay_s=2.0, max_delay_s=100.0, max_attempts=3))
        self.assertEqual([d.nominal_s for d in schedule], [2.0, 3.0, 4.5])

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        self.assertEqual(build_schedule(_policy(max_attempts=0)), ())

    def test_single_attempt(self) -> None:
        schedule = build_schedule(_policy(max_attempts=1))
        self.assertEqual(schedule, (RetryDelay(attempt=1, nominal_s=1.0, min_s=1.0, max_s=1.0),))

    def test_no_jitter_collapses_bounds_onto_nominal(self) -> None:
        for delay in build_schedule(_policy(jitter_ratio=0.0)):
            self.assertEqual(delay.min_s, delay.nominal_s)
            self.assertEqual(delay.max_s, delay.nominal_s)

    def test_jitter_bounds_are_relative_to_nominal(self) -> None:
        schedule = build_schedule(_policy(jitter_ratio=0.25, max_delay_s=1000.0, max_attempts=3))
        for delay in schedule:
            self.assertAlmostEqual(delay.min_s, delay.nominal_s * 0.75)
            self.assertAlmostEqual(delay.max_s, delay.nominal_s * 1.25)

    def test_upper_jitter_bound_is_capped_at_policy_maximum(self) -> None:
        schedule = build_schedule(_policy(jitter_ratio=0.5, max_delay_s=5.0, max_attempts=5))
        capped = [d for d in schedule if d.nominal_s == 5.0]
        self.assertTrue(capped)
        for delay in capped:
            self.assertEqual(delay.max_s, 5.0)
            self.assertAlmostEqual(delay.min_s, 2.5)

    def test_bounds_never_exceed_cap_or_go_negative(self) -> None:
        for delay in build_schedule(_policy(jitter_ratio=0.99, max_delay_s=7.0, max_attempts=10)):
            self.assertLessEqual(delay.max_s, 7.0)
            self.assertGreaterEqual(delay.min_s, 0.0)
            self.assertLessEqual(delay.min_s, delay.nominal_s)
            self.assertLessEqual(delay.nominal_s, delay.max_s)

    def test_schedule_is_deterministic(self) -> None:
        policy = _policy(jitter_ratio=0.3, max_attempts=8, max_delay_s=50.0)
        self.assertEqual(build_schedule(policy), build_schedule(policy))

    def test_large_attempt_count_does_not_overflow(self) -> None:
        schedule = build_schedule(_policy(max_attempts=2000, max_delay_s=60.0))
        self.assertEqual(len(schedule), 2000)
        self.assertEqual(schedule[-1].nominal_s, 60.0)

    def test_rejects_non_policy_argument(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            build_schedule({"base_delay_s": 1})  # type: ignore[arg-type]


class TestPickJitteredDelay(unittest.TestCase):
    def setUp(self) -> None:
        self.delay = RetryDelay(attempt=1, nominal_s=4.0, min_s=2.0, max_s=6.0)

    def test_fraction_zero_is_lower_bound(self) -> None:
        self.assertEqual(pick_jittered_delay(self.delay, 0.0), 2.0)

    def test_fraction_one_is_upper_bound(self) -> None:
        self.assertEqual(pick_jittered_delay(self.delay, 1.0), 6.0)

    def test_fraction_half_is_midpoint(self) -> None:
        self.assertEqual(pick_jittered_delay(self.delay, 0.5), 4.0)

    def test_integer_fraction_is_accepted(self) -> None:
        self.assertEqual(pick_jittered_delay(self.delay, 1), 6.0)

    def test_fraction_below_zero_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"fraction must be in \[0, 1\], got -0.1"):
            pick_jittered_delay(self.delay, -0.1)

    def test_fraction_above_one_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"fraction must be in \[0, 1\]"):
            pick_jittered_delay(self.delay, 1.01)

    def test_non_finite_fraction_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be finite"):
            pick_jittered_delay(self.delay, float("nan"))

    def test_bool_fraction_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be a real number, got bool"):
            pick_jittered_delay(self.delay, True)

    def test_rejects_non_delay_argument(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "delay must be a RetryDelay, got tuple"):
            pick_jittered_delay((1.0,), 0.5)  # type: ignore[arg-type]


class TestCheckBudget(unittest.TestCase):
    def test_nominal_and_worst_case_totals(self) -> None:
        schedule = build_schedule(_policy(jitter_ratio=0.5, max_delay_s=1000.0, max_attempts=3))
        result = check_budget(schedule, 100.0)
        self.assertIsInstance(result, BudgetCheck)
        self.assertEqual(result.budget_s, 100.0)
        self.assertAlmostEqual(result.nominal_total_s, 1.0 + 2.0 + 4.0)
        self.assertAlmostEqual(result.worst_case_total_s, 1.5 + 3.0 + 6.0)
        self.assertTrue(result.fits_nominal)
        self.assertTrue(result.fits_worst_case)

    def test_worst_case_exceeding_budget_while_nominal_fits(self) -> None:
        schedule = build_schedule(_policy(jitter_ratio=0.5, max_delay_s=1000.0, max_attempts=3))
        # nominal 7.0 <= 7.0, worst case 10.5 > 7.0
        result = check_budget(schedule, 7.0)
        self.assertTrue(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_budget_exactly_equal_to_total_fits(self) -> None:
        schedule = build_schedule(_policy(max_attempts=2))
        result = check_budget(schedule, 3.0)
        self.assertTrue(result.fits_nominal)
        self.assertTrue(result.fits_worst_case)

    def test_budget_just_below_total_does_not_fit(self) -> None:
        schedule = build_schedule(_policy(max_attempts=2))
        result = check_budget(schedule, 2.999)
        self.assertFalse(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_empty_schedule_fits_zero_budget(self) -> None:
        result = check_budget((), 0)
        self.assertEqual(result.nominal_total_s, 0.0)
        self.assertEqual(result.worst_case_total_s, 0.0)
        self.assertTrue(result.fits_nominal)
        self.assertTrue(result.fits_worst_case)

    def test_list_schedule_is_accepted(self) -> None:
        schedule = list(build_schedule(_policy(max_attempts=2)))
        self.assertTrue(check_budget(schedule, 3.0).fits_nominal)

    def test_negative_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            check_budget((), -1.0)

    def test_non_finite_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be finite"):
            check_budget((), float("inf"))

    def test_string_budget_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be a real number, got str"):
            check_budget((), "10")  # type: ignore[arg-type]

    def test_malformed_schedule_item_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule items must be RetryDelay, got float"):
            check_budget([1.0], 10.0)  # type: ignore[list-item]


class TestPolicyFromMapping(unittest.TestCase):
    def test_required_keys_only_uses_defaults(self) -> None:
        policy = policy_from_mapping({"base_delay_s": 1, "max_delay_s": 8, "max_attempts": 3})
        self.assertEqual(policy, RetryPolicy(base_delay_s=1.0, max_delay_s=8.0, max_attempts=3))

    def test_all_keys(self) -> None:
        policy = policy_from_mapping(
            {
                "base_delay_s": 0.5,
                "multiplier": 3,
                "max_delay_s": 9.0,
                "max_attempts": 2,
                "jitter_ratio": 0.1,
                "total_budget_s": 20,
            }
        )
        self.assertEqual(policy.multiplier, 3.0)
        self.assertEqual(policy.jitter_ratio, 0.1)
        self.assertEqual(policy.total_budget_s, 20.0)

    def test_missing_required_keys_are_named_sorted(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"missing keys: base_delay_s, max_attempts"):
            policy_from_mapping({"max_delay_s": 1.0})

    def test_empty_mapping_reports_all_required_keys(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "missing keys: base_delay_s, max_attempts, max_delay_s"):
            policy_from_mapping({})

    def test_unknown_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unknown keys: extra, typo"):
            policy_from_mapping(
                {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1, "typo": 1, "extra": 2}
            )

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "keys must be strings"):
            policy_from_mapping({1: "x", "base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1})  # type: ignore[dict-item]

    def test_non_mapping_record_is_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy record must be a mapping, got list"):
            policy_from_mapping([("base_delay_s", 1)])  # type: ignore[arg-type]

    def test_value_validation_still_applies(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer"):
            policy_from_mapping({"base_delay_s": 1, "max_delay_s": 2, "max_attempts": "3"})

    def test_none_optional_budget_is_accepted(self) -> None:
        policy = policy_from_mapping(
            {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1, "total_budget_s": None}
        )
        self.assertIsNone(policy.total_budget_s)


if __name__ == "__main__":
    unittest.main()
