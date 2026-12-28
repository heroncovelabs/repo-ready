import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_076 import (
    DEFAULT_MULTIPLIER,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    compute_retry_schedule,
    jittered_delay,
    max_retries_within_budget,
    policy_from_mapping,
)


def _policy(**overrides) -> RetryPolicy:
    values = {"base_delay_s": 1.0, "max_delay_s": 100.0, "max_retries": 5}
    values.update(overrides)
    return RetryPolicy(**values)


class TestPolicyDefaults(unittest.TestCase):
    def test_default_multiplier_and_optional_fields(self) -> None:
        policy = _policy()
        self.assertEqual(policy.multiplier, DEFAULT_MULTIPLIER)
        self.assertEqual(DEFAULT_MULTIPLIER, 2.0)
        self.assertEqual(policy.jitter_ratio, 0.0)
        self.assertIsNone(policy.total_budget_s)

    def test_policy_and_results_are_frozen(self) -> None:
        policy = _policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.base_delay_s = 2.0  # type: ignore[misc]
        schedule = compute_retry_schedule(policy)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.worst_case_total_s = 0.0  # type: ignore[misc]


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_without_jitter(self) -> None:
        schedule = compute_retry_schedule(_policy())
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [1.0, 2.0, 4.0, 8.0, 16.0])

    def test_attempts_are_one_based_and_ascending(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=3))
        self.assertEqual([a.attempt for a in schedule.attempts], [1, 2, 3])

    def test_custom_multiplier(self) -> None:
        schedule = compute_retry_schedule(_policy(multiplier=3.0, max_retries=3))
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [1.0, 3.0, 9.0])

    def test_multiplier_one_is_constant(self) -> None:
        schedule = compute_retry_schedule(_policy(multiplier=1.0, max_retries=4))
        self.assertEqual({a.nominal_delay_s for a in schedule.attempts}, {1.0})

    def test_delays_are_capped_at_max_delay(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=10))
        self.assertEqual(schedule.attempts[-1].nominal_delay_s, 100.0)
        self.assertEqual(schedule.attempts[6].nominal_delay_s, 64.0)
        self.assertEqual(schedule.attempts[7].nominal_delay_s, 100.0)
        self.assertTrue(all(a.nominal_delay_s <= 100.0 for a in schedule.attempts))

    def test_base_equal_to_cap_is_constant(self) -> None:
        schedule = compute_retry_schedule(RetryPolicy(base_delay_s=5.0, max_delay_s=5.0, max_retries=3))
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [5.0, 5.0, 5.0])

    def test_zero_base_delay_gives_zero_waits(self) -> None:
        schedule = compute_retry_schedule(_policy(base_delay_s=0.0, max_retries=3))
        self.assertEqual(schedule.worst_case_total_s, 0.0)
        self.assertEqual(schedule.best_case_total_s, 0.0)

    def test_zero_retries_gives_empty_schedule(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=0))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual(schedule.worst_case_total_s, 0.0)
        self.assertEqual(schedule.best_case_total_s, 0.0)
        self.assertTrue(schedule.within_budget)

    def test_schedule_is_deterministic(self) -> None:
        policy = _policy(jitter_ratio=0.25, total_budget_s=50.0)
        self.assertEqual(compute_retry_schedule(policy), compute_retry_schedule(policy))

    def test_returns_retry_schedule_with_tuple_attempts(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=2))
        self.assertIsInstance(schedule, RetrySchedule)
        self.assertIsInstance(schedule.attempts, tuple)
        self.assertIsInstance(schedule.attempts[0], RetryAttempt)


class TestJitterBounds(unittest.TestCase):
    def test_min_and_max_bounds_from_ratio(self) -> None:
        schedule = compute_retry_schedule(_policy(jitter_ratio=0.5, max_retries=2))
        first, second = schedule.attempts
        self.assertEqual((first.min_delay_s, first.max_delay_s), (0.5, 1.5))
        self.assertEqual((second.min_delay_s, second.max_delay_s), (1.0, 3.0))

    def test_upper_bound_is_capped_at_max_delay(self) -> None:
        schedule = compute_retry_schedule(_policy(jitter_ratio=0.5, max_retries=8))
        last = schedule.attempts[-1]
        self.assertEqual(last.nominal_delay_s, 100.0)
        self.assertEqual(last.min_delay_s, 50.0)
        self.assertEqual(last.max_delay_s, 100.0)

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        schedule = compute_retry_schedule(_policy(jitter_ratio=1.0, max_retries=2))
        self.assertEqual(schedule.attempts[0].min_delay_s, 0.0)
        self.assertEqual(schedule.attempts[0].max_delay_s, 2.0)

    def test_zero_jitter_makes_bounds_equal_nominal(self) -> None:
        for attempt in compute_retry_schedule(_policy(jitter_ratio=0.0)).attempts:
            self.assertEqual(attempt.min_delay_s, attempt.nominal_delay_s)
            self.assertEqual(attempt.max_delay_s, attempt.nominal_delay_s)

    def test_min_never_exceeds_nominal_never_exceeds_max(self) -> None:
        for attempt in compute_retry_schedule(_policy(jitter_ratio=0.3, max_retries=9)).attempts:
            self.assertLessEqual(attempt.min_delay_s, attempt.nominal_delay_s)
            self.assertLessEqual(attempt.nominal_delay_s, attempt.max_delay_s)


class TestCumulativeTotals(unittest.TestCase):
    def test_cumulative_worst_case_per_attempt(self) -> None:
        schedule = compute_retry_schedule(_policy(jitter_ratio=0.0, max_retries=4))
        self.assertEqual([a.cumulative_max_s for a in schedule.attempts], [1.0, 3.0, 7.0, 15.0])

    def test_worst_and_best_case_totals(self) -> None:
        schedule = compute_retry_schedule(_policy(jitter_ratio=0.5, max_retries=3))
        self.assertEqual(schedule.worst_case_total_s, 1.5 + 3.0 + 6.0)
        self.assertEqual(schedule.best_case_total_s, 0.5 + 1.0 + 2.0)


class TestBudget(unittest.TestCase):
    def test_no_budget_is_always_within(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=20))
        self.assertIsNone(schedule.budget_s)
        self.assertTrue(schedule.within_budget)

    def test_total_exactly_at_budget_is_within(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=3, total_budget_s=7.0))
        self.assertEqual(schedule.worst_case_total_s, 7.0)
        self.assertTrue(schedule.within_budget)

    def test_total_over_budget_is_not_within(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=3, total_budget_s=6.9))
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.budget_s, 6.9)

    def test_jitter_worst_case_is_what_counts_against_budget(self) -> None:
        # Best case 0.5+1+2 = 3.5 fits in 4, worst case 1.5+3+6 = 10.5 does not.
        schedule = compute_retry_schedule(_policy(jitter_ratio=0.5, max_retries=3, total_budget_s=4.0))
        self.assertLessEqual(schedule.best_case_total_s, 4.0)
        self.assertFalse(schedule.within_budget)

    def test_zero_budget_with_zero_retries_is_within(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=0, total_budget_s=0.0))
        self.assertTrue(schedule.within_budget)

    def test_zero_budget_with_retries_is_not_within(self) -> None:
        schedule = compute_retry_schedule(_policy(max_retries=1, total_budget_s=0.0))
        self.assertFalse(schedule.within_budget)

    def test_max_retries_within_budget_counts_leading_attempts(self) -> None:
        policy = _policy(max_retries=10)
        self.assertEqual(max_retries_within_budget(policy, 0.0), 0)
        self.assertEqual(max_retries_within_budget(policy, 1.0), 1)
        self.assertEqual(max_retries_within_budget(policy, 6.9), 2)
        self.assertEqual(max_retries_within_budget(policy, 7.0), 3)
        self.assertEqual(max_retries_within_budget(policy, 1e9), 10)

    def test_max_retries_within_budget_uses_worst_case_jitter(self) -> None:
        policy = _policy(jitter_ratio=0.5, max_retries=5)
        # Worst-case cumulative: 1.5, 4.5, 10.5, ...
        self.assertEqual(max_retries_within_budget(policy, 4.4), 1)
        self.assertEqual(max_retries_within_budget(policy, 4.5), 2)

    def test_max_retries_within_budget_rejects_bad_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s"):
            max_retries_within_budget(_policy(), -1.0)
        with self.assertRaisesRegex(RetryScheduleError, "budget_s"):
            max_retries_within_budget(_policy(), float("nan"))
        with self.assertRaisesRegex(RetryScheduleError, "budget_s"):
            max_retries_within_budget(_policy(), True)

    def test_max_retries_within_budget_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "RetryPolicy"):
            max_retries_within_budget({"base_delay_s": 1}, 5.0)  # type: ignore[arg-type]


class TestJitteredDelay(unittest.TestCase):
    def setUp(self) -> None:
        self.attempt = compute_retry_schedule(_policy(jitter_ratio=0.5, max_retries=1)).attempts[0]

    def test_unit_endpoints_select_bounds(self) -> None:
        self.assertEqual(jittered_delay(self.attempt, 0.0), 0.5)
        self.assertEqual(jittered_delay(self.attempt, 1.0), 1.5)

    def test_midpoint(self) -> None:
        self.assertEqual(jittered_delay(self.attempt, 0.5), 1.0)

    def test_result_stays_within_bounds(self) -> None:
        for step in range(11):
            value = jittered_delay(self.attempt, step / 10)
            self.assertGreaterEqual(value, self.attempt.min_delay_s)
            self.assertLessEqual(value, self.attempt.max_delay_s)

    def test_zero_jitter_returns_nominal_for_any_unit(self) -> None:
        attempt = compute_retry_schedule(_policy(max_retries=1)).attempts[0]
        self.assertEqual(jittered_delay(attempt, 0.37), 1.0)

    def test_unit_below_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit"):
            jittered_delay(self.attempt, -0.01)

    def test_unit_above_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit"):
            jittered_delay(self.attempt, 1.01)

    def test_unit_nan_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit"):
            jittered_delay(self.attempt, float("nan"))

    def test_unit_bool_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit"):
            jittered_delay(self.attempt, True)  # type: ignore[arg-type]

    def test_non_attempt_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "RetryAttempt"):
            jittered_delay(1.0, 0.5)  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def assertInvalid(self, field: str, **overrides) -> None:
        with self.assertRaisesRegex(RetryScheduleError, field):
            _policy(**overrides)

    def test_negative_base_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s=-1.0)

    def test_nan_base_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s=float("nan"))

    def test_infinite_base_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s=float("inf"))

    def test_string_base_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s="1")

    def test_bool_base_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s=True)

    def test_negative_max_delay(self) -> None:
        self.assertInvalid("max_delay_s", max_delay_s=-1.0, base_delay_s=0.0)

    def test_base_above_max_delay(self) -> None:
        self.assertInvalid("base_delay_s", base_delay_s=200.0)

    def test_negative_max_retries(self) -> None:
        self.assertInvalid("max_retries", max_retries=-1)

    def test_float_max_retries(self) -> None:
        self.assertInvalid("max_retries", max_retries=2.0)

    def test_bool_max_retries(self) -> None:
        self.assertInvalid("max_retries", max_retries=True)

    def test_multiplier_below_one(self) -> None:
        self.assertInvalid("multiplier", multiplier=0.5)

    def test_multiplier_nan(self) -> None:
        self.assertInvalid("multiplier", multiplier=float("nan"))

    def test_multiplier_bool(self) -> None:
        self.assertInvalid("multiplier", multiplier=True)

    def test_jitter_above_one(self) -> None:
        self.assertInvalid("jitter_ratio", jitter_ratio=1.5)

    def test_jitter_negative(self) -> None:
        self.assertInvalid("jitter_ratio", jitter_ratio=-0.1)

    def test_jitter_infinite(self) -> None:
        self.assertInvalid("jitter_ratio", jitter_ratio=float("inf"))

    def test_negative_budget(self) -> None:
        self.assertInvalid("total_budget_s", total_budget_s=-1.0)

    def test_nan_budget(self) -> None:
        self.assertInvalid("total_budget_s", total_budget_s=float("nan"))

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            _policy(max_retries=-1)

    def test_error_does_not_echo_value(self) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            _policy(max_retries=-424242)
        self.assertNotIn("424242", str(ctx.exception))

    def test_compute_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "RetryPolicy"):
            compute_retry_schedule({"base_delay_s": 1.0})  # type: ignore[arg-type]


class TestPolicyFromMapping(unittest.TestCase):
    def test_required_fields_only(self) -> None:
        policy = policy_from_mapping({"base_delay_s": 1, "max_delay_s": 8, "max_retries": 3})
        self.assertEqual(policy, RetryPolicy(base_delay_s=1, max_delay_s=8, max_retries=3))

    def test_all_optional_fields(self) -> None:
        policy = policy_from_mapping(
            {
                "base_delay_s": 0.5,
                "max_delay_s": 10.0,
                "max_retries": 4,
                "multiplier": 3.0,
                "jitter_ratio": 0.2,
                "total_budget_s": 30.0,
            }
        )
        self.assertEqual(policy.multiplier, 3.0)
        self.assertEqual(policy.jitter_ratio, 0.2)
        self.assertEqual(policy.total_budget_s, 30.0)

    def test_empty_mapping_reports_missing_field(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "missing policy field"):
            policy_from_mapping({})

    def test_each_required_field_is_enforced(self) -> None:
        full = {"base_delay_s": 1.0, "max_delay_s": 8.0, "max_retries": 3}
        for key in full:
            with self.subTest(key=key):
                record = dict(full)
                del record[key]
                with self.assertRaisesRegex(RetryScheduleError, key):
                    policy_from_mapping(record)

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unknown policy field: bogus"):
            policy_from_mapping({"base_delay_s": 1, "max_delay_s": 8, "max_retries": 3, "bogus": 1})

    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [], "policy", 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RetryScheduleError, "mapping"):
                    policy_from_mapping(bad)  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 8, "max_retries": 3, 7: "x"}
        with self.assertRaisesRegex(RetryScheduleError, "strings"):
            policy_from_mapping(record)  # type: ignore[dict-item]

    def test_wrong_value_type_rejected_through_validation(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_retries"):
            policy_from_mapping({"base_delay_s": 1, "max_delay_s": 8, "max_retries": "3"})

    def test_invalid_optional_value_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio"):
            policy_from_mapping(
                {"base_delay_s": 1, "max_delay_s": 8, "max_retries": 3, "jitter_ratio": 2.0}
            )


class TestEndToEnd(unittest.TestCase):
    def test_mapping_to_schedule_to_concrete_delays(self) -> None:
        policy = policy_from_mapping(
            {"base_delay_s": 1, "max_delay_s": 4, "max_retries": 4, "jitter_ratio": 0.0, "total_budget_s": 10}
        )
        schedule = compute_retry_schedule(policy)
        self.assertEqual([jittered_delay(a, 0.5) for a in schedule.attempts], [1.0, 2.0, 4.0, 4.0])
        self.assertEqual(schedule.worst_case_total_s, 11.0)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(max_retries_within_budget(policy, 10.0), 3)


if __name__ == "__main__":
    unittest.main()
