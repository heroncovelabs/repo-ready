import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_176 import (
    MAX_ATTEMPTS_LIMIT,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    compute_schedule,
    policy_from_mapping,
)


def delays(schedule: RetrySchedule) -> list[float]:
    return [item.delay_s for item in schedule.attempts]


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_is_capped(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=10, max_attempts=6))
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0, 8.0, 10.0, 10.0])
        self.assertEqual([item.attempt for item in schedule.attempts], [1, 2, 3, 4, 5, 6])

    def test_custom_multiplier(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, max_delay_s=100, max_attempts=4, multiplier=3)
        self.assertEqual(delays(compute_schedule(policy)), [0.5, 1.5, 4.5, 13.5])

    def test_multiplier_one_is_constant(self) -> None:
        policy = RetryPolicy(base_delay_s=2, max_delay_s=2, max_attempts=3, multiplier=1)
        self.assertEqual(delays(compute_schedule(policy)), [2.0, 2.0, 2.0])

    def test_jitter_bounds_are_clamped_to_cap(self) -> None:
        policy = RetryPolicy(base_delay_s=4, max_delay_s=10, max_attempts=3, jitter_ratio=0.5)
        bounds = [(a.min_delay_s, a.max_delay_s) for a in compute_schedule(policy).attempts]
        self.assertEqual(bounds, [(2.0, 6.0), (4.0, 10.0), (5.0, 10.0)])

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=2, jitter_ratio=1)
        attempts = compute_schedule(policy).attempts
        self.assertEqual([a.min_delay_s for a in attempts], [0.0, 0.0])
        self.assertEqual([a.max_delay_s for a in attempts], [2.0, 4.0])

    def test_cumulative_totals(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=4, max_attempts=4, jitter_ratio=0.5)
        schedule = compute_schedule(policy)
        self.assertEqual([a.cumulative_min_s for a in schedule.attempts], [0.5, 1.5, 3.5, 5.5])
        self.assertEqual([a.cumulative_max_s for a in schedule.attempts], [1.5, 4.5, 8.5, 12.5])
        self.assertEqual(schedule.total_min_s, 5.5)
        self.assertEqual(schedule.total_max_s, 12.5)

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=1, max_attempts=0, budget_s=0))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual(schedule.total_min_s, 0.0)
        self.assertEqual(schedule.total_max_s, 0.0)
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 0)

    def test_zero_delays(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=0, max_delay_s=0, max_attempts=3))
        self.assertEqual(delays(schedule), [0.0, 0.0, 0.0])
        self.assertEqual(schedule.total_max_s, 0.0)

    def test_attempt_limit_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=60, max_attempts=MAX_ATTEMPTS_LIMIT, multiplier=10)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule.attempts), MAX_ATTEMPTS_LIMIT)
        self.assertEqual(schedule.attempts[-1].delay_s, 60.0)

    def test_is_deterministic(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=30, max_attempts=12, jitter_ratio=0.25)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_results_are_immutable(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=1, max_attempts=1))
        self.assertIsInstance(schedule.attempts[0], RetryAttempt)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.attempts[0].delay_s = 5.0  # type: ignore[misc]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(TypeError, "policy must be a RetryPolicy"):
            compute_schedule({"base_delay_s": 1})  # type: ignore[arg-type]


class TestBudget(unittest.TestCase):
    def schedule(self, budget: float | None) -> RetrySchedule:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=4, budget_s=budget)
        return compute_schedule(policy)  # worst-case cumulative: 1, 3, 7, 15

    def test_no_budget_always_fits(self) -> None:
        schedule = self.schedule(None)
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 4)

    def test_exact_budget_fits(self) -> None:
        schedule = self.schedule(15)
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 4)

    def test_budget_exceeded(self) -> None:
        schedule = self.schedule(7.5)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 3)

    def test_zero_budget(self) -> None:
        schedule = self.schedule(0)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 0)

    def test_budget_uses_worst_case_jitter(self) -> None:
        policy = RetryPolicy(
            base_delay_s=2, max_delay_s=10, max_attempts=2, multiplier=1, jitter_ratio=0.5, budget_s=4
        )
        schedule = compute_schedule(policy)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget, 1)


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, error: type[Exception], message: str, **overrides: object) -> None:
        fields: dict[str, object] = {"base_delay_s": 1, "max_delay_s": 10, "max_attempts": 3}
        fields.update(overrides)
        with self.assertRaisesRegex(error, message):
            RetryPolicy(**fields)  # type: ignore[arg-type]

    def test_rejects_non_numeric_values(self) -> None:
        self.assert_invalid(TypeError, "base_delay_s must be a number", base_delay_s="1")
        self.assert_invalid(TypeError, "max_delay_s must be a number", max_delay_s=None)
        self.assert_invalid(TypeError, "multiplier must be a number", multiplier=True)
        self.assert_invalid(TypeError, "jitter_ratio must be a number", jitter_ratio=[0.1])
        self.assert_invalid(TypeError, "budget_s must be a number", budget_s="60")

    def test_rejects_non_finite_values(self) -> None:
        self.assert_invalid(ValueError, "base_delay_s must be finite", base_delay_s=float("nan"))
        self.assert_invalid(ValueError, "max_delay_s must be finite", max_delay_s=float("inf"))
        self.assert_invalid(ValueError, "budget_s must be finite", budget_s=float("inf"))

    def test_rejects_out_of_range_values(self) -> None:
        self.assert_invalid(ValueError, "base_delay_s must be >= 0", base_delay_s=-1)
        self.assert_invalid(ValueError, "max_delay_s must be >= base_delay_s", max_delay_s=0.5)
        self.assert_invalid(ValueError, "multiplier must be >= 1", multiplier=0.9)
        self.assert_invalid(ValueError, "jitter_ratio must be between 0 and 1", jitter_ratio=-0.1)
        self.assert_invalid(ValueError, "jitter_ratio must be between 0 and 1", jitter_ratio=1.5)
        self.assert_invalid(ValueError, "budget_s must be >= 0", budget_s=-0.1)

    def test_rejects_bad_max_attempts(self) -> None:
        self.assert_invalid(TypeError, "max_attempts must be an int", max_attempts=2.0)
        self.assert_invalid(TypeError, "max_attempts must be an int", max_attempts=True)
        self.assert_invalid(ValueError, "max_attempts must be between 0 and", max_attempts=-1)
        self.assert_invalid(ValueError, "max_attempts must be between 0 and", max_attempts=MAX_ATTEMPTS_LIMIT + 1)


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy(self) -> None:
        record = {"base_delay_s": 0.5, "max_delay_s": 5, "max_attempts": 3, "jitter_ratio": 0.2, "budget_s": 20}
        self.assertEqual(
            policy_from_mapping(record),
            RetryPolicy(base_delay_s=0.5, max_delay_s=5, max_attempts=3, jitter_ratio=0.2, budget_s=20),
        )

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "record must be a mapping"):
            policy_from_mapping([("base_delay_s", 1)])  # type: ignore[arg-type]

    def test_rejects_empty_record(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing field\\(s\\): base_delay_s, max_delay_s, max_attempts"):
            policy_from_mapping({})

    def test_rejects_unknown_fields_in_sorted_order(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 1, "max_attempts": 1, "zeta": 1, "alpha": 2}
        with self.assertRaisesRegex(ValueError, "unknown field\\(s\\): alpha, zeta"):
            policy_from_mapping(record)

    def test_rejects_mistyped_field(self) -> None:
        with self.assertRaisesRegex(TypeError, "max_attempts must be an int"):
            policy_from_mapping({"base_delay_s": 1, "max_delay_s": 1, "max_attempts": "3"})


if __name__ == "__main__":
    unittest.main()
