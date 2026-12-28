import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_036 import (
    MAX_ATTEMPTS_LIMIT,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    RetryStep,
    build_schedule,
    parse_policy,
)


class BuildScheduleTests(unittest.TestCase):
    def test_exponential_delays_are_capped(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=5, max_attempts=5))
        self.assertEqual([step.attempt for step in schedule.steps], [1, 2, 3, 4, 5])
        self.assertEqual([step.delay_s for step in schedule.steps], [1.0, 2.0, 4.0, 5.0, 5.0])
        self.assertEqual(schedule.total_min_s, 17.0)
        self.assertEqual(schedule.total_max_s, 17.0)

    def test_cumulative_bounds_accumulate_in_order(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=10, max_attempts=3))
        self.assertEqual([step.cumulative_min_s for step in schedule.steps], [1.0, 3.0, 7.0])
        self.assertEqual([step.cumulative_max_s for step in schedule.steps], [1.0, 3.0, 7.0])

    def test_jitter_bounds_and_hard_cap(self) -> None:
        policy = RetryPolicy(base_delay_s=2, max_delay_s=5, max_attempts=3, jitter_ratio=0.5)
        steps = build_schedule(policy).steps
        self.assertEqual(steps[0], RetryStep(1, 2.0, 1.0, 3.0, 1.0, 3.0))
        self.assertEqual((steps[1].delay_s, steps[1].min_delay_s, steps[1].max_delay_s), (4.0, 2.0, 5.0))
        self.assertEqual((steps[2].delay_s, steps[2].min_delay_s, steps[2].max_delay_s), (5.0, 2.5, 5.0))
        self.assertEqual(steps[-1].cumulative_min_s, 5.5)
        self.assertEqual(steps[-1].cumulative_max_s, 13.0)

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        steps = build_schedule(RetryPolicy(base_delay_s=3, max_delay_s=3, max_attempts=2, jitter_ratio=1)).steps
        self.assertEqual([step.min_delay_s for step in steps], [0.0, 0.0])
        self.assertEqual([step.max_delay_s for step in steps], [3.0, 3.0])

    def test_custom_multiplier(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, max_delay_s=100, max_attempts=4, multiplier=3)
        delays = [step.delay_s for step in build_schedule(policy).steps]
        self.assertEqual(delays, [0.5, 1.5, 4.5, 13.5])

    def test_multiplier_one_is_constant(self) -> None:
        policy = RetryPolicy(base_delay_s=2, max_delay_s=2, max_attempts=3, multiplier=1)
        self.assertEqual([step.delay_s for step in build_schedule(policy).steps], [2.0, 2.0, 2.0])

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=1, max_attempts=0, budget_s=0))
        self.assertEqual(schedule, RetrySchedule((), 0.0, 0.0, 0.0))
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 0)

    def test_zero_delays_are_allowed(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=0, max_delay_s=0, max_attempts=2))
        self.assertEqual([step.delay_s for step in schedule.steps], [0.0, 0.0])
        self.assertEqual(schedule.total_max_s, 0.0)

    def test_large_attempt_count_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=60, max_attempts=MAX_ATTEMPTS_LIMIT, multiplier=10)
        schedule = build_schedule(policy)
        self.assertEqual(len(schedule.steps), MAX_ATTEMPTS_LIMIT)
        self.assertEqual(schedule.steps[-1].delay_s, 60.0)
        self.assertTrue(math.isfinite(schedule.total_max_s))

    def test_schedule_is_deterministic(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=30, max_attempts=8, jitter_ratio=0.2, budget_s=60)
        self.assertEqual(build_schedule(policy), build_schedule(policy))

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be a RetryPolicy"):
            build_schedule({"base_delay_s": 1})  # type: ignore[arg-type]


class BudgetTests(unittest.TestCase):
    def test_no_budget_is_always_within(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=4))
        self.assertIsNone(schedule.budget_s)
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 4)

    def test_budget_exactly_met_is_within(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=3, budget_s=7))
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 3)

    def test_budget_exceeded_reports_fitting_prefix(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=4, budget_s=6.9))
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 2)

    def test_budget_uses_worst_case_jitter(self) -> None:
        policy = RetryPolicy(base_delay_s=2, max_delay_s=10, max_attempts=2, jitter_ratio=0.5, budget_s=6)
        schedule = build_schedule(policy)
        self.assertEqual(schedule.total_min_s, 3.0)
        self.assertEqual(schedule.total_max_s, 9.0)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 1)

    def test_zero_budget_allows_only_zero_delays(self) -> None:
        schedule = build_schedule(RetryPolicy(base_delay_s=1, max_delay_s=1, max_attempts=2, budget_s=0))
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 0)


class RetryPolicyValidationTests(unittest.TestCase):
    def test_numbers_are_normalized_to_float(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=2, max_attempts=1, multiplier=2, budget_s=3)
        self.assertIsInstance(policy.base_delay_s, float)
        self.assertIsInstance(policy.max_delay_s, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.budget_s, float)

    def test_policy_is_frozen(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=2, max_attempts=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.max_attempts = 5  # type: ignore[misc]

    def test_invalid_values(self) -> None:
        valid = {"base_delay_s": 1.0, "max_delay_s": 10.0, "max_attempts": 3}
        cases = [
            ({"base_delay_s": -1}, "base_delay_s must not be negative"),
            ({"base_delay_s": "1"}, "base_delay_s must be a number"),
            ({"base_delay_s": True}, "base_delay_s must be a number"),
            ({"base_delay_s": math.nan}, "base_delay_s must be finite"),
            ({"max_delay_s": math.inf}, "max_delay_s must be finite"),
            ({"max_delay_s": 0.5}, "max_delay_s must be greater than or equal to base_delay_s"),
            ({"multiplier": 0.5}, "multiplier must be at least 1"),
            ({"multiplier": None}, "multiplier must be a number"),
            ({"jitter_ratio": 1.5}, "jitter_ratio must be between 0 and 1"),
            ({"jitter_ratio": -0.1}, "jitter_ratio must not be negative"),
            ({"max_attempts": 2.0}, "max_attempts must be an integer"),
            ({"max_attempts": False}, "max_attempts must be an integer"),
            ({"max_attempts": -1}, "max_attempts must be between 0 and"),
            ({"max_attempts": MAX_ATTEMPTS_LIMIT + 1}, "max_attempts must be between 0 and"),
            ({"budget_s": -5}, "budget_s must not be negative"),
            ({"budget_s": "60"}, "budget_s must be a number"),
        ]
        for override, message in cases:
            with self.subTest(override=override):
                with self.assertRaisesRegex(RetryScheduleError, message):
                    RetryPolicy(**{**valid, **override})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class ParsePolicyTests(unittest.TestCase):
    def test_parses_required_fields_with_defaults(self) -> None:
        policy = parse_policy({"base_delay_s": 1, "max_delay_s": 30, "max_attempts": 5})
        self.assertEqual(policy, RetryPolicy(base_delay_s=1.0, max_delay_s=30.0, max_attempts=5))
        self.assertEqual(policy.multiplier, 2.0)
        self.assertEqual(policy.jitter_ratio, 0.0)
        self.assertIsNone(policy.budget_s)

    def test_parses_optional_fields(self) -> None:
        record = {
            "base_delay_s": 0.25,
            "max_delay_s": 4,
            "max_attempts": 6,
            "multiplier": 1.5,
            "jitter_ratio": 0.1,
            "budget_s": 20,
        }
        policy = parse_policy(record)
        self.assertEqual(policy.multiplier, 1.5)
        self.assertEqual(policy.jitter_ratio, 0.1)
        self.assertEqual(policy.budget_s, 20.0)

    def test_explicit_null_budget(self) -> None:
        policy = parse_policy({"base_delay_s": 1, "max_delay_s": 1, "max_attempts": 1, "budget_s": None})
        self.assertIsNone(policy.budget_s)

    def test_rejects_non_mapping(self) -> None:
        for record in (None, [], "base_delay_s=1", 3):
            with self.subTest(record=record):
                with self.assertRaisesRegex(RetryScheduleError, "must be a mapping"):
                    parse_policy(record)  # type: ignore[arg-type]

    def test_rejects_empty_record(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "record is empty"):
            parse_policy({})

    def test_rejects_missing_fields_in_declared_order(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"missing retry policy field\(s\): max_delay_s, max_attempts$"):
            parse_policy({"base_delay_s": 1})

    def test_rejects_unknown_fields_sorted(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1, "zeta": 1, "alpha": 2, 7: 3}
        with self.assertRaisesRegex(RetryScheduleError, r"unknown retry policy field\(s\): 7, alpha, zeta$"):
            parse_policy(record)

    def test_rejects_malformed_values(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer"):
            parse_policy({"base_delay_s": 1, "max_delay_s": 2, "max_attempts": "3"})

    def test_does_not_mutate_record(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1}
        snapshot = dict(record)
        parse_policy(record)
        self.assertEqual(record, snapshot)


if __name__ == "__main__":
    unittest.main()
