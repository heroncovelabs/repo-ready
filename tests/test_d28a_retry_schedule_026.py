import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_026 import (
    MAX_ATTEMPTS_LIMIT,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    build_schedule,
    jitter_at,
    within_budget,
)


def policy(**overrides) -> RetryPolicy:
    values = dict(
        max_attempts=5,
        base_delay_s=1.0,
        multiplier=2.0,
        max_delay_s=10.0,
        jitter_ratio=0.0,
        total_budget_s=None,
    )
    values.update(overrides)
    return RetryPolicy(**values)


def attempt(**overrides) -> RetryAttempt:
    values = dict(index=1, nominal_delay_s=2.0, min_delay_s=1.0, max_delay_s=3.0)
    values.update(overrides)
    return RetryAttempt(**values)


class TestHappyPath(unittest.TestCase):
    def test_exponential_growth_without_jitter(self) -> None:
        schedule = build_schedule(policy())
        self.assertEqual(
            [a.nominal_delay_s for a in schedule.attempts], [1.0, 2.0, 4.0, 8.0]
        )
        self.assertEqual([a.index for a in schedule.attempts], [1, 2, 3, 4])
        self.assertFalse(schedule.truncated)
        self.assertEqual(schedule.worst_case_total_s, 15.0)

    def test_no_jitter_means_min_equals_nominal_equals_max(self) -> None:
        for a in build_schedule(policy()).attempts:
            self.assertEqual(a.min_delay_s, a.nominal_delay_s)
            self.assertEqual(a.max_delay_s, a.nominal_delay_s)

    def test_cap_applies(self) -> None:
        schedule = build_schedule(policy(max_attempts=7))
        self.assertEqual(
            [a.nominal_delay_s for a in schedule.attempts],
            [1.0, 2.0, 4.0, 8.0, 10.0, 10.0],
        )

    def test_jitter_bounds_are_symmetric(self) -> None:
        schedule = build_schedule(policy(jitter_ratio=0.5))
        first, second = schedule.attempts[0], schedule.attempts[1]
        self.assertEqual((first.min_delay_s, first.max_delay_s), (0.5, 1.5))
        self.assertEqual((second.min_delay_s, second.max_delay_s), (1.0, 3.0))

    def test_jitter_upper_bound_is_capped_at_max_delay(self) -> None:
        last = build_schedule(policy(jitter_ratio=0.5)).attempts[-1]
        self.assertEqual(last.nominal_delay_s, 8.0)
        self.assertEqual(last.max_delay_s, 10.0)
        self.assertEqual(last.min_delay_s, 4.0)

    def test_worst_case_total_uses_max_bounds(self) -> None:
        schedule = build_schedule(policy(jitter_ratio=0.5))
        self.assertEqual(schedule.worst_case_total_s, 1.5 + 3.0 + 6.0 + 10.0)

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        first = build_schedule(policy(jitter_ratio=1.0)).attempts[0]
        self.assertEqual(first.min_delay_s, 0.0)
        self.assertEqual(first.max_delay_s, 2.0)

    def test_jitter_at_maps_unit_interval_onto_bounds(self) -> None:
        a = attempt(min_delay_s=1.0, max_delay_s=3.0)
        self.assertEqual(jitter_at(a, 0.0), 1.0)
        self.assertEqual(jitter_at(a, 0.5), 2.0)
        self.assertEqual(jitter_at(a, 1.0), 3.0)

    def test_schedule_is_deterministic(self) -> None:
        p = policy(jitter_ratio=0.25, total_budget_s=30.0)
        self.assertEqual(build_schedule(p), build_schedule(p))

    def test_records_are_frozen(self) -> None:
        schedule = build_schedule(policy())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.truncated = True  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.attempts[0].index = 9  # type: ignore[misc]


class TestBudget(unittest.TestCase):
    def test_budget_exactly_equal_keeps_everything(self) -> None:
        schedule = build_schedule(policy(total_budget_s=15.0))
        self.assertEqual(len(schedule.attempts), 4)
        self.assertFalse(schedule.truncated)

    def test_budget_truncates_to_longest_prefix(self) -> None:
        schedule = build_schedule(policy(total_budget_s=6.5))
        self.assertEqual([a.index for a in schedule.attempts], [1, 2])
        self.assertEqual(schedule.worst_case_total_s, 3.0)
        self.assertTrue(schedule.truncated)

    def test_budget_smaller_than_first_wait_yields_empty_schedule(self) -> None:
        schedule = build_schedule(policy(total_budget_s=0.5))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual(schedule.worst_case_total_s, 0.0)
        self.assertTrue(schedule.truncated)

    def test_zero_budget_yields_empty_schedule(self) -> None:
        schedule = build_schedule(policy(total_budget_s=0.0))
        self.assertEqual(schedule.attempts, ())
        self.assertTrue(schedule.truncated)

    def test_budget_uses_worst_case_with_jitter(self) -> None:
        # Nominal total would be 3.0 (1+2) but worst case is 1.5+3.0=4.5.
        schedule = build_schedule(policy(jitter_ratio=0.5, total_budget_s=4.0))
        self.assertEqual([a.index for a in schedule.attempts], [1])
        self.assertTrue(schedule.truncated)

    def test_no_budget_never_truncates(self) -> None:
        schedule = build_schedule(policy(max_attempts=50, max_delay_s=10.0))
        self.assertEqual(len(schedule.attempts), 49)
        self.assertFalse(schedule.truncated)

    def test_within_budget_true_and_false(self) -> None:
        schedule = build_schedule(policy())
        self.assertTrue(within_budget(schedule, 15.0))
        self.assertTrue(within_budget(schedule, 100.0))
        self.assertFalse(within_budget(schedule, 14.999))

    def test_within_budget_on_empty_schedule(self) -> None:
        empty = build_schedule(policy(total_budget_s=0.0))
        self.assertTrue(within_budget(empty, 0.0))


class TestBoundaries(unittest.TestCase):
    def test_single_attempt_has_no_waits(self) -> None:
        schedule = build_schedule(policy(max_attempts=1))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual(schedule.worst_case_total_s, 0.0)
        self.assertFalse(schedule.truncated)

    def test_zero_base_delay_stays_zero(self) -> None:
        schedule = build_schedule(policy(base_delay_s=0.0, max_delay_s=5.0))
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [0.0] * 4)

    def test_multiplier_one_is_constant(self) -> None:
        schedule = build_schedule(policy(multiplier=1.0, max_attempts=4))
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [1.0, 1.0, 1.0])

    def test_base_equal_to_cap(self) -> None:
        schedule = build_schedule(policy(base_delay_s=10.0, max_delay_s=10.0))
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [10.0] * 4)

    def test_jitter_zero_and_one_are_allowed(self) -> None:
        build_schedule(policy(jitter_ratio=0.0))
        build_schedule(policy(jitter_ratio=1.0))

    def test_budget_zero_is_allowed(self) -> None:
        self.assertEqual(build_schedule(policy(total_budget_s=0)).attempts, ())

    def test_max_attempts_limit_is_accepted(self) -> None:
        schedule = build_schedule(policy(max_attempts=MAX_ATTEMPTS_LIMIT))
        self.assertEqual(len(schedule.attempts), MAX_ATTEMPTS_LIMIT - 1)

    def test_huge_growth_does_not_overflow(self) -> None:
        schedule = build_schedule(
            policy(max_attempts=2000, multiplier=1e300, base_delay_s=1.0, max_delay_s=5.0)
        )
        self.assertEqual(schedule.attempts[-1].nominal_delay_s, 5.0)

    def test_ints_are_accepted_as_floats(self) -> None:
        schedule = build_schedule(
            RetryPolicy(max_attempts=3, base_delay_s=1, multiplier=2, max_delay_s=4)
        )
        self.assertEqual([a.nominal_delay_s for a in schedule.attempts], [1.0, 2.0])


class TestOrdering(unittest.TestCase):
    def test_attempt_indexes_are_consecutive_from_one(self) -> None:
        schedule = build_schedule(policy(max_attempts=8, jitter_ratio=0.3))
        self.assertEqual([a.index for a in schedule.attempts], list(range(1, 8)))

    def test_nominal_delays_are_non_decreasing(self) -> None:
        schedule = build_schedule(policy(max_attempts=12, multiplier=1.5))
        delays = [a.nominal_delay_s for a in schedule.attempts]
        self.assertEqual(delays, sorted(delays))

    def test_result_types(self) -> None:
        schedule = build_schedule(policy())
        self.assertIsInstance(schedule, RetrySchedule)
        self.assertIsInstance(schedule.attempts, tuple)
        self.assertIsInstance(schedule.attempts[0], RetryAttempt)


class TestPolicyValidation(unittest.TestCase):
    def assertRejects(self, message_part: str, **overrides) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            policy(**overrides)
        self.assertIn(message_part, str(ctx.exception))

    def test_max_attempts_zero_rejected(self) -> None:
        self.assertRejects("max_attempts must be between 1", max_attempts=0)

    def test_max_attempts_above_limit_rejected(self) -> None:
        self.assertRejects("max_attempts", max_attempts=MAX_ATTEMPTS_LIMIT + 1)

    def test_max_attempts_float_rejected(self) -> None:
        self.assertRejects("max_attempts must be an int", max_attempts=3.0)

    def test_max_attempts_bool_rejected(self) -> None:
        self.assertRejects("max_attempts must be an int", max_attempts=True)

    def test_base_delay_negative_rejected(self) -> None:
        self.assertRejects("base_delay_s must be >= 0", base_delay_s=-0.1)

    def test_base_delay_nan_rejected(self) -> None:
        self.assertRejects("base_delay_s must be finite", base_delay_s=float("nan"))

    def test_base_delay_inf_rejected(self) -> None:
        self.assertRejects("base_delay_s must be finite", base_delay_s=float("inf"))

    def test_base_delay_string_rejected(self) -> None:
        self.assertRejects("base_delay_s must be a real number", base_delay_s="1")

    def test_base_delay_none_rejected(self) -> None:
        self.assertRejects("base_delay_s must be a real number", base_delay_s=None)

    def test_multiplier_below_one_rejected(self) -> None:
        self.assertRejects("multiplier must be >= 1", multiplier=0.9)

    def test_multiplier_bool_rejected(self) -> None:
        self.assertRejects("multiplier must be a real number", multiplier=True)

    def test_cap_below_base_rejected(self) -> None:
        self.assertRejects("max_delay_s (5.0) must be >= base_delay_s (6.0)",
                           base_delay_s=6.0, max_delay_s=5.0)

    def test_jitter_above_one_rejected(self) -> None:
        self.assertRejects("jitter_ratio must be within [0, 1]", jitter_ratio=1.01)

    def test_jitter_negative_rejected(self) -> None:
        self.assertRejects("jitter_ratio must be within [0, 1]", jitter_ratio=-0.1)

    def test_budget_negative_rejected(self) -> None:
        self.assertRejects("total_budget_s must be >= 0", total_budget_s=-1.0)

    def test_budget_nan_rejected(self) -> None:
        self.assertRejects("total_budget_s must be finite", total_budget_s=float("nan"))

    def test_budget_wrong_type_rejected(self) -> None:
        self.assertRejects("total_budget_s must be a real number", total_budget_s="10")


class TestRecordValidation(unittest.TestCase):
    def test_attempt_index_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "index must be between 1"):
            attempt(index=0)

    def test_attempt_index_bool_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "index must be an int"):
            attempt(index=True)

    def test_attempt_bounds_out_of_order_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "expected min <= nominal <= max"):
            attempt(min_delay_s=2.5, nominal_delay_s=2.0, max_delay_s=3.0)

    def test_attempt_negative_delay_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "delays must be >= 0"):
            attempt(min_delay_s=-1.0, nominal_delay_s=-0.5, max_delay_s=0.0)

    def test_attempt_nan_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be finite"):
            attempt(nominal_delay_s=float("nan"))

    def test_build_schedule_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy"):
            build_schedule({"max_attempts": 3})  # type: ignore[arg-type]

    def test_jitter_at_rejects_non_attempt(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be a RetryAttempt"):
            jitter_at((1, 2, 3), 0.5)  # type: ignore[arg-type]

    def test_jitter_at_rejects_unit_out_of_range(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be within"):
            jitter_at(attempt(), 1.5)

    def test_jitter_at_rejects_nan_unit(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be finite"):
            jitter_at(attempt(), float("nan"))

    def test_within_budget_rejects_non_schedule(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a RetrySchedule"):
            within_budget([], 1.0)  # type: ignore[arg-type]

    def test_within_budget_rejects_negative_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            within_budget(build_schedule(policy()), -1.0)

    def test_within_budget_rejects_bool_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be a real number"):
            within_budget(build_schedule(policy()), True)

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            policy(max_attempts=0)


if __name__ == "__main__":
    unittest.main()
