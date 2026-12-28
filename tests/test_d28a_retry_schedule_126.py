import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_126 import (
    MAX_RETRIES,
    RetryDelay,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    compute_schedule,
    policy_from_mapping,
)


def nominal_delays(schedule: RetrySchedule) -> list[float]:
    return [delay.nominal_delay for delay in schedule.delays]


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_capped_at_max_delay(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=10, retries=6))
        self.assertEqual(nominal_delays(schedule), [1.0, 2.0, 4.0, 8.0, 10.0, 10.0])
        self.assertEqual([d.attempt for d in schedule.delays], [1, 2, 3, 4, 5, 6])
        self.assertEqual(schedule.total_max, 35.0)

    def test_no_jitter_bounds_collapse(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=0.5, max_delay=4, retries=3))
        self.assertEqual(
            schedule.delays[2],
            RetryDelay(
                attempt=3,
                nominal_delay=2.0,
                min_delay=2.0,
                max_delay=2.0,
                cumulative_min=3.5,
                cumulative_max=3.5,
                within_budget=True,
            ),
        )
        self.assertEqual(schedule.total_min, schedule.total_max)

    def test_jitter_bounds(self) -> None:
        policy = RetryPolicy(base_delay=2, max_delay=8, retries=3, jitter=0.25)
        schedule = compute_schedule(policy)
        self.assertEqual([d.min_delay for d in schedule.delays], [1.5, 3.0, 6.0])
        self.assertEqual([d.max_delay for d in schedule.delays], [2.0, 4.0, 8.0])
        self.assertEqual((schedule.total_min, schedule.total_max), (10.5, 14.0))

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, retries=3, jitter=1))
        self.assertEqual([d.min_delay for d in schedule.delays], [0.0, 0.0, 0.0])
        self.assertEqual(schedule.total_min, 0.0)

    def test_custom_multiplier(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=100, retries=4, multiplier=3)
        self.assertEqual(nominal_delays(compute_schedule(policy)), [1.0, 3.0, 9.0, 27.0])

    def test_multiplier_one_is_constant(self) -> None:
        policy = RetryPolicy(base_delay=1.5, max_delay=1.5, retries=3, multiplier=1)
        self.assertEqual(nominal_delays(compute_schedule(policy)), [1.5, 1.5, 1.5])

    def test_cumulative_bounds_are_running_sums(self) -> None:
        policy = RetryPolicy(base_delay=0.1, max_delay=30, retries=8, jitter=0.3)
        schedule = compute_schedule(policy)
        running_min = running_max = 0.0
        for delay in schedule.delays:
            running_min += delay.min_delay
            running_max += delay.max_delay
            self.assertTrue(math.isclose(delay.cumulative_min, running_min))
            self.assertTrue(math.isclose(delay.cumulative_max, running_max))
            self.assertLessEqual(delay.min_delay, delay.max_delay)
            self.assertLessEqual(delay.max_delay, 30)

    def test_deterministic_and_frozen(self) -> None:
        policy = RetryPolicy(base_delay=0.2, max_delay=5, retries=10, jitter=0.5, budget=12)
        first = compute_schedule(policy)
        self.assertEqual(first, compute_schedule(policy))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.budget = 1.0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.retries = 1  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_zero_retries_is_empty_schedule(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=2, retries=0, budget=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual((schedule.total_min, schedule.total_max), (0.0, 0.0))
        self.assertTrue(schedule.within_budget)
        self.assertIsNone(schedule.first_over_budget)

    def test_zero_base_delay_stays_zero(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=0, max_delay=0, retries=3))
        self.assertEqual(nominal_delays(schedule), [0.0, 0.0, 0.0])

    def test_max_retries_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=60, retries=MAX_RETRIES, multiplier=10)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule.delays), MAX_RETRIES)
        self.assertEqual(schedule.delays[-1].nominal_delay, 60.0)
        self.assertTrue(math.isfinite(schedule.total_max))

    def test_base_delay_equal_to_max_delay(self) -> None:
        policy = RetryPolicy(base_delay=3, max_delay=3, retries=2)
        self.assertEqual(nominal_delays(compute_schedule(policy)), [3.0, 3.0])


class TestBudget(unittest.TestCase):
    def test_no_budget_always_within(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=1000, retries=10))
        self.assertIsNone(schedule.budget)
        self.assertTrue(schedule.within_budget)
        self.assertIsNone(schedule.first_over_budget)

    def test_budget_exactly_met_is_within(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, retries=3, budget=7))
        self.assertEqual(schedule.budget, 7.0)
        self.assertTrue(schedule.within_budget)

    def test_budget_exceeded_reports_first_attempt(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=4, retries=5, budget=7.5)
        schedule = compute_schedule(policy)
        self.assertEqual([d.within_budget for d in schedule.delays], [True, True, True, False, False])
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.first_over_budget, 4)

    def test_budget_uses_worst_case_not_jittered_minimum(self) -> None:
        policy = RetryPolicy(base_delay=4, max_delay=4, retries=2, jitter=1, budget=5)
        schedule = compute_schedule(policy)
        self.assertEqual(schedule.total_min, 0.0)
        self.assertEqual(schedule.first_over_budget, 2)

    def test_zero_budget(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=0.1, max_delay=1, retries=1, budget=0))
        self.assertEqual(schedule.first_over_budget, 1)


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **overrides: object) -> None:
        fields: dict[str, object] = {"base_delay": 1, "max_delay": 10, "retries": 3}
        fields.update(overrides)
        with self.assertRaises(RetryScheduleError) as ctx:
            RetryPolicy(**fields)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_negative_base_delay(self) -> None:
        self.assert_invalid("base_delay must be >= 0, got -1.0", base_delay=-1)

    def test_max_delay_below_base(self) -> None:
        self.assert_invalid("max_delay must be >= base_delay (5.0), got 2.0", base_delay=5, max_delay=2)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be >= 1, got 0.5", multiplier=0.5)

    def test_jitter_out_of_range(self) -> None:
        self.assert_invalid("jitter must be between 0 and 1, got 1.5", jitter=1.5)
        self.assert_invalid("jitter must be between 0 and 1, got -0.1", jitter=-0.1)

    def test_negative_budget(self) -> None:
        self.assert_invalid("budget must be >= 0, got -1.0", budget=-1)

    def test_retries_bounds(self) -> None:
        self.assert_invalid(f"retries must be between 0 and {MAX_RETRIES}, got -1", retries=-1)
        self.assert_invalid(
            f"retries must be between 0 and {MAX_RETRIES}, got {MAX_RETRIES + 1}",
            retries=MAX_RETRIES + 1,
        )

    def test_retries_must_be_integer(self) -> None:
        self.assert_invalid("retries must be an integer, got float", retries=3.0)
        self.assert_invalid("retries must be an integer, got bool", retries=True)

    def test_non_numeric_values(self) -> None:
        self.assert_invalid("base_delay must be a number, got str", base_delay="1")
        self.assert_invalid("max_delay must be a number, got NoneType", max_delay=None)
        self.assert_invalid("jitter must be a number, got bool", jitter=False)
        self.assert_invalid("budget must be a number, got str", budget="10")

    def test_non_finite_values(self) -> None:
        self.assert_invalid("max_delay must be finite, got inf", max_delay=math.inf)
        self.assert_invalid("multiplier must be finite, got nan", multiplier=math.nan)
        self.assert_invalid("budget must be finite, got inf", budget=math.inf)
        self.assert_invalid(
            "max_delay must be finite, got an integer too large", max_delay=10**400
        )

    def test_compute_rejects_non_policy(self) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            compute_schedule({"base_delay": 1})  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a RetryPolicy, got dict")


class TestPolicyFromMapping(unittest.TestCase):
    def assert_rejected(self, record: object, message: str) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            policy_from_mapping(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)

    def test_minimal_record_uses_defaults(self) -> None:
        policy = policy_from_mapping({"base_delay": 1, "max_delay": 8, "retries": 2})
        self.assertEqual(policy, RetryPolicy(base_delay=1, max_delay=8, retries=2))
        self.assertEqual((policy.multiplier, policy.jitter, policy.budget), (2.0, 0.0, None))

    def test_full_record(self) -> None:
        record = {
            "base_delay": 0.5,
            "max_delay": 8,
            "retries": 4,
            "multiplier": 3,
            "jitter": 0.5,
            "budget": 20,
        }
        schedule = compute_schedule(policy_from_mapping(record))
        self.assertEqual(nominal_delays(schedule), [0.5, 1.5, 4.5, 8.0])
        self.assertTrue(schedule.within_budget)

    def test_empty_record(self) -> None:
        self.assert_rejected({}, "record is missing required field(s): base_delay, max_delay, retries")

    def test_missing_field(self) -> None:
        self.assert_rejected(
            {"base_delay": 1, "max_delay": 2}, "record is missing required field(s): retries"
        )

    def test_unknown_fields_sorted(self) -> None:
        record = {"base_delay": 1, "max_delay": 2, "retries": 1, "zeta": 1, "alpha": 2}
        self.assert_rejected(record, "record has unknown field(s): alpha, zeta")

    def test_non_mapping(self) -> None:
        self.assert_rejected([("base_delay", 1)], "record must be a mapping, got list")
        self.assert_rejected(None, "record must be a mapping, got NoneType")

    def test_non_string_keys(self) -> None:
        self.assert_rejected({1: "x", "base_delay": 1}, "record keys must be strings")

    def test_malformed_value(self) -> None:
        record = {"base_delay": "fast", "max_delay": 2, "retries": 1}
        self.assert_rejected(record, "base_delay must be a number, got str")


if __name__ == "__main__":
    unittest.main()
