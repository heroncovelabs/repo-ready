import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_116 import (
    MAX_ATTEMPTS_LIMIT,
    RetryAttempt,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    compute_schedule,
    policy_from_mapping,
)


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_is_capped(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=5, max_attempts=5))
        self.assertEqual([a.delay for a in schedule.attempts], [1.0, 2.0, 4.0, 5.0, 5.0])
        self.assertEqual([a.attempt for a in schedule.attempts], [1, 2, 3, 4, 5])
        self.assertEqual(schedule.total_min, 17.0)
        self.assertEqual(schedule.total_max, 17.0)

    def test_jitter_bounds_never_exceed_cap(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, max_attempts=4, jitter=0.5))
        self.assertEqual(
            schedule.attempts,
            (
                RetryAttempt(1, 1.0, 0.5, 1.5, 0.5, 1.5),
                RetryAttempt(2, 2.0, 1.0, 3.0, 1.5, 4.5),
                RetryAttempt(3, 4.0, 2.0, 4.0, 3.5, 8.5),
                RetryAttempt(4, 4.0, 2.0, 4.0, 5.5, 12.5),
            ),
        )

    def test_custom_multiplier_and_rounding(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=0.1, max_delay=10, max_attempts=3, multiplier=3))
        self.assertEqual([a.delay for a in schedule.attempts], [0.1, 0.3, 0.9])
        self.assertEqual(schedule.total_max, 1.3)

    def test_is_deterministic(self) -> None:
        policy = RetryPolicy(base_delay=0.25, max_delay=30, max_attempts=12, jitter=0.2, budget=60)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=1, max_attempts=0, budget=0))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual((schedule.total_min, schedule.total_max), (0.0, 0.0))
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget(), ())

    def test_boundary_values(self) -> None:
        zero = compute_schedule(RetryPolicy(base_delay=0, max_delay=0, max_attempts=3, multiplier=1, jitter=1))
        self.assertEqual({(a.delay, a.min_delay, a.max_delay) for a in zero.attempts}, {(0.0, 0.0, 0.0)})
        full_jitter = compute_schedule(RetryPolicy(base_delay=2, max_delay=8, max_attempts=1, jitter=1))
        self.assertEqual(full_jitter.attempts[0], RetryAttempt(1, 2.0, 0.0, 4.0, 0.0, 4.0))

    def test_max_attempts_limit_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=60, max_attempts=MAX_ATTEMPTS_LIMIT, multiplier=10)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule.attempts), MAX_ATTEMPTS_LIMIT)
        self.assertEqual(schedule.attempts[-1].delay, 60.0)

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay": 1, "max_delay": 1, "max_attempts": 1})


class TestBudget(unittest.TestCase):
    def schedule(self, budget: float | None) -> RetrySchedule:
        return compute_schedule(RetryPolicy(base_delay=1, max_delay=8, max_attempts=4, jitter=0.5, budget=budget))

    def test_no_budget_always_fits(self) -> None:
        schedule = self.schedule(None)
        self.assertTrue(schedule.within_budget)
        self.assertEqual(schedule.attempts_within_budget(), schedule.attempts)

    def test_budget_equal_to_worst_case_fits(self) -> None:
        schedule = self.schedule(18.5)
        self.assertEqual(schedule.total_max, 18.5)
        self.assertTrue(schedule.within_budget)

    def test_budget_exceeded_truncates_in_order(self) -> None:
        schedule = self.schedule(5)
        self.assertFalse(schedule.within_budget)
        self.assertEqual([a.attempt for a in schedule.attempts_within_budget()], [1, 2])

    def test_zero_budget_allows_nothing(self) -> None:
        self.assertEqual(self.schedule(0).attempts_within_budget(), ())


class TestRetryPolicyValidation(unittest.TestCase):
    def test_policy_is_frozen(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=2, max_attempts=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.base_delay = 3  # type: ignore[misc]

    def test_rejects_invalid_values(self) -> None:
        valid = {"base_delay": 1, "max_delay": 10, "max_attempts": 3}
        cases = [
            ({"base_delay": -1}, "base_delay must be >= 0"),
            ({"base_delay": "1"}, "base_delay must be a number"),
            ({"base_delay": True}, "base_delay must be a number"),
            ({"base_delay": float("nan")}, "base_delay must be finite"),
            ({"max_delay": float("inf")}, "max_delay must be finite"),
            ({"max_delay": 0.5}, "max_delay must be >= base_delay"),
            ({"multiplier": 0.9}, "multiplier must be >= 1"),
            ({"multiplier": None}, "multiplier must be a number"),
            ({"jitter": -0.1}, "jitter must be between 0 and 1"),
            ({"jitter": 1.5}, "jitter must be between 0 and 1"),
            ({"max_attempts": 2.0}, "max_attempts must be an integer"),
            ({"max_attempts": False}, "max_attempts must be an integer"),
            ({"max_attempts": -1}, "max_attempts must be between 0"),
            ({"max_attempts": MAX_ATTEMPTS_LIMIT + 1}, "max_attempts must be between 0"),
            ({"budget": -1}, "budget must be >= 0"),
            ({"budget": "60"}, "budget must be a number"),
            ({"budget": float("nan")}, "budget must be finite"),
        ]
        for override, message in cases:
            with self.subTest(override=override):
                with self.assertRaisesRegex(RetryScheduleError, message):
                    RetryPolicy(**{**valid, **override})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy_with_defaults(self) -> None:
        policy = policy_from_mapping({"base_delay": 0.5, "max_delay": 4, "max_attempts": 2})
        self.assertEqual(policy, RetryPolicy(base_delay=0.5, max_delay=4, max_attempts=2))
        self.assertEqual((policy.multiplier, policy.jitter, policy.budget), (2.0, 0.0, None))

    def test_accepts_all_optional_fields(self) -> None:
        record = {"base_delay": 1, "max_delay": 4, "max_attempts": 2, "multiplier": 3, "jitter": 0.1, "budget": 9}
        self.assertEqual(policy_from_mapping(record), RetryPolicy(**record))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (None, "must be a mapping"),
            ([("base_delay", 1)], "must be a mapping"),
            ({}, "missing: base_delay, max_attempts, max_delay"),
            ({"base_delay": 1, "max_delay": 2}, "missing: max_attempts"),
            ({"base_delay": 1, "max_delay": 2, "max_attempts": 1, "rush": 1, "cap": 2}, "unknown keys: cap, rush"),
            ({1: 1, "base_delay": 1, "max_delay": 2, "max_attempts": 1}, "keys must be strings"),
            ({"base_delay": "x", "max_delay": 2, "max_attempts": 1}, "base_delay must be a number"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaisesRegex(RetryScheduleError, message):
                    policy_from_mapping(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
