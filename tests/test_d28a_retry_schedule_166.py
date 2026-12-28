import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_166 import (
    MAX_ATTEMPTS_LIMIT,
    BudgetCheck,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    check_budget,
    compute_schedule,
    policy_from_mapping,
)


def policy(**overrides: object) -> RetryPolicy:
    fields = {"base_delay_s": 1, "multiplier": 2, "max_delay_s": 10, "max_attempts": 5}
    fields.update(overrides)
    return RetryPolicy(**fields)  # type: ignore[arg-type]


class TestComputeSchedule(unittest.TestCase):
    def test_capped_exponential_delays(self) -> None:
        schedule = compute_schedule(policy())
        self.assertEqual([a.attempt for a in schedule.attempts], [1, 2, 3, 4, 5])
        self.assertEqual([a.delay_s for a in schedule.attempts], [1.0, 2.0, 4.0, 8.0, 10.0])
        self.assertEqual(schedule.total_min_s, 25.0)
        self.assertEqual(schedule.total_max_s, 25.0)

    def test_jitter_bounds_and_cumulative_totals(self) -> None:
        schedule = compute_schedule(policy(max_attempts=3, max_delay_s=3, jitter_ratio=0.5))
        self.assertEqual(
            schedule.attempts,
            (
                RetryAttempt(1, 1.0, 0.5, 1.5, 0.5, 1.5),
                RetryAttempt(2, 2.0, 1.0, 3.0, 1.5, 4.5),
                RetryAttempt(3, 3.0, 1.5, 3.0, 3.0, 7.5),
            ),
        )
        self.assertEqual((schedule.total_min_s, schedule.total_max_s), (3.0, 7.5))

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        schedule = compute_schedule(policy(max_attempts=2, jitter_ratio=1))
        self.assertEqual([a.min_delay_s for a in schedule.attempts], [0.0, 0.0])
        self.assertEqual([a.max_delay_s for a in schedule.attempts], [2.0, 4.0])

    def test_values_are_rounded_to_microseconds(self) -> None:
        schedule = compute_schedule(
            policy(base_delay_s=0.1, multiplier=1, max_delay_s=0.1, max_attempts=3)
        )
        self.assertEqual([a.cumulative_max_s for a in schedule.attempts], [0.1, 0.2, 0.3])

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_schedule(policy(max_attempts=0))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual((schedule.total_min_s, schedule.total_max_s), (0.0, 0.0))

    def test_zero_base_delay(self) -> None:
        schedule = compute_schedule(policy(base_delay_s=0, max_delay_s=0, jitter_ratio=0.5))
        self.assertEqual(schedule.total_max_s, 0.0)

    def test_multiplier_one_is_constant(self) -> None:
        schedule = compute_schedule(policy(base_delay_s=3, multiplier=1))
        self.assertEqual({a.delay_s for a in schedule.attempts}, {3.0})

    def test_attempt_limit_does_not_overflow(self) -> None:
        schedule = compute_schedule(
            policy(multiplier=1e300, max_delay_s=60, max_attempts=MAX_ATTEMPTS_LIMIT)
        )
        self.assertEqual(len(schedule.attempts), MAX_ATTEMPTS_LIMIT)
        self.assertEqual(schedule.attempts[-1].delay_s, 60.0)
        self.assertTrue(math.isfinite(schedule.total_max_s))

    def test_deterministic_and_frozen(self) -> None:
        first = compute_schedule(policy(jitter_ratio=0.25))
        self.assertEqual(first, compute_schedule(policy(jitter_ratio=0.25)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.attempts[0].delay_s = 0  # type: ignore[misc]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            compute_schedule({"base_delay_s": 1})  # type: ignore[arg-type]


class TestRetryPolicyValidation(unittest.TestCase):
    def test_normalizes_numbers_to_float(self) -> None:
        p = policy()
        self.assertEqual(
            (p.base_delay_s, p.multiplier, p.max_delay_s, p.jitter_ratio),
            (1.0, 2.0, 10.0, 0.0),
        )
        self.assertIsInstance(p.base_delay_s, float)

    def test_boundary_values_accepted(self) -> None:
        p = policy(base_delay_s=0, multiplier=1, max_delay_s=0, max_attempts=0, jitter_ratio=1)
        self.assertEqual(p.max_attempts, 0)
        self.assertEqual(policy(max_attempts=MAX_ATTEMPTS_LIMIT).max_attempts, MAX_ATTEMPTS_LIMIT)

    def test_invalid_values(self) -> None:
        cases = [
            ({"base_delay_s": -1}, "base_delay_s must be >= 0"),
            ({"multiplier": 0.5}, "multiplier must be >= 1"),
            ({"max_delay_s": 0.5}, r"max_delay_s must be >= base_delay_s \(1.0\), got 0.5"),
            ({"jitter_ratio": -0.1}, "jitter_ratio must be between 0 and 1"),
            ({"jitter_ratio": 1.5}, "jitter_ratio must be between 0 and 1"),
            ({"max_attempts": -1}, "max_attempts must be between 0 and 1000, got -1"),
            ({"max_attempts": MAX_ATTEMPTS_LIMIT + 1}, "max_attempts must be between 0 and"),
            ({"max_attempts": 2.0}, "max_attempts must be an integer, got float"),
            ({"max_attempts": True}, "max_attempts must be an integer, got bool"),
            ({"base_delay_s": "1"}, "base_delay_s must be a number, got str"),
            ({"multiplier": None}, "multiplier must be a number, got NoneType"),
            ({"jitter_ratio": False}, "jitter_ratio must be a number, got bool"),
            ({"max_delay_s": math.inf}, "max_delay_s must be finite, got inf"),
            ({"base_delay_s": math.nan}, "base_delay_s must be finite, got nan"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(RetryScheduleError, message):
                    policy(**overrides)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            policy(multiplier=0)


class TestCheckBudget(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = compute_schedule(policy(max_attempts=3, max_delay_s=3, jitter_ratio=0.5))

    def test_fits_when_worst_case_within_budget(self) -> None:
        result = check_budget(self.schedule, 10)
        self.assertEqual(result, BudgetCheck(10.0, 7.5, 3))
        self.assertTrue(result.fits)

    def test_exact_budget_fits(self) -> None:
        result = check_budget(self.schedule, 7.5)
        self.assertTrue(result.fits)
        self.assertEqual(result.attempts_within_budget, 3)

    def test_over_budget_counts_leading_attempts(self) -> None:
        result = check_budget(self.schedule, 4.5)
        self.assertFalse(result.fits)
        self.assertEqual(result.attempts_within_budget, 2)

    def test_zero_budget(self) -> None:
        result = check_budget(self.schedule, 0)
        self.assertEqual((result.fits, result.attempts_within_budget), (False, 0))

    def test_empty_schedule_always_fits(self) -> None:
        result = check_budget(compute_schedule(policy(max_attempts=0)), 0)
        self.assertEqual(result, BudgetCheck(0.0, 0.0, 0))
        self.assertTrue(result.fits)

    def test_invalid_budget(self) -> None:
        cases = [
            (-1, "budget_s must be >= 0, got -1.0"),
            (math.inf, "budget_s must be finite"),
            ("5", "budget_s must be a number, got str"),
            (True, "budget_s must be a number, got bool"),
        ]
        for budget, message in cases:
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(RetryScheduleError, message):
                    check_budget(self.schedule, budget)  # type: ignore[arg-type]

    def test_rejects_non_schedule(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a RetrySchedule"):
            check_budget([], 1)  # type: ignore[arg-type]


class TestPolicyFromMapping(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = {"base_delay_s": 0.5, "multiplier": 3, "max_delay_s": 5, "max_attempts": 4}
        self.assertEqual(policy_from_mapping(record), RetryPolicy(0.5, 3, 5, 4))

    def test_optional_jitter(self) -> None:
        record = {
            "base_delay_s": 1,
            "multiplier": 2,
            "max_delay_s": 4,
            "max_attempts": 2,
            "jitter_ratio": 0.1,
        }
        self.assertEqual(policy_from_mapping(record).jitter_ratio, 0.1)

    def test_empty_record_lists_missing_fields_sorted(self) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            policy_from_mapping({})
        self.assertEqual(
            str(ctx.exception),
            "missing policy field(s): base_delay_s, max_attempts, max_delay_s, multiplier",
        )

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay_s": 1, "zeta": 1, "alpha": 2}
        with self.assertRaises(RetryScheduleError) as ctx:
            policy_from_mapping(record)
        self.assertEqual(str(ctx.exception), "unknown policy field(s): alpha, zeta")

    def test_malformed_field_value(self) -> None:
        record = {"base_delay_s": "fast", "multiplier": 2, "max_delay_s": 4, "max_attempts": 2}
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a number, got str"):
            policy_from_mapping(record)

    def test_non_mapping_record(self) -> None:
        for record in (None, [("base_delay_s", 1)], "base_delay_s=1"):
            with self.subTest(record=record):
                with self.assertRaisesRegex(RetryScheduleError, "record must be a mapping"):
                    policy_from_mapping(record)  # type: ignore[arg-type]

    def test_round_trip_through_schedule(self) -> None:
        record = {"base_delay_s": 1, "multiplier": 2, "max_delay_s": 10, "max_attempts": 5}
        schedule = compute_schedule(policy_from_mapping(record))
        self.assertIsInstance(schedule, RetrySchedule)
        self.assertEqual(schedule.total_max_s, 25.0)


if __name__ == "__main__":
    unittest.main()
