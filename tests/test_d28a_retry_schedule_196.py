import unittest

from repo_ready.d28a_retry_schedule_196 import (
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    RetryStep,
    compute_schedule,
    policy_from_mapping,
)


class TestComputeSchedule(unittest.TestCase):
    def test_capped_exponential_delays(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=0.5, max_delay=4, max_attempts=6))
        self.assertEqual([step.delay for step in schedule.steps], [0.5, 1.0, 2.0, 4.0, 4.0, 4.0])
        self.assertEqual([step.attempt for step in schedule.steps], [1, 2, 3, 4, 5, 6])
        self.assertEqual([step.cumulative for step in schedule.steps], [0.5, 1.5, 3.5, 7.5, 11.5, 15.5])
        self.assertEqual(schedule.total_delay, 15.5)
        self.assertEqual(schedule.worst_case_total, 15.5)

    def test_jitter_bounds_respect_cap(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, max_attempts=4, jitter=0.5))
        self.assertEqual(
            schedule.steps,
            (
                RetryStep(attempt=1, delay=1.0, low=0.5, high=1.5, cumulative=1.0, cumulative_high=1.5),
                RetryStep(attempt=2, delay=2.0, low=1.0, high=3.0, cumulative=3.0, cumulative_high=4.5),
                RetryStep(attempt=3, delay=4.0, low=2.0, high=4.0, cumulative=7.0, cumulative_high=8.5),
                RetryStep(attempt=4, delay=4.0, low=2.0, high=4.0, cumulative=11.0, cumulative_high=12.5),
            ),
        )
        for step in schedule.steps:
            self.assertLessEqual(step.low, step.delay)
            self.assertLessEqual(step.delay, step.high)
            self.assertLessEqual(step.high, 4.0)

    def test_custom_multiplier(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=100, max_attempts=4, multiplier=3))
        self.assertEqual([step.delay for step in schedule.steps], [1.0, 3.0, 9.0, 27.0])

    def test_is_deterministic(self) -> None:
        policy = RetryPolicy(base_delay=0.25, max_delay=10, max_attempts=8, jitter=0.25, budget=30)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_zero_attempts_gives_empty_schedule(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=2, max_attempts=0, budget=0))
        self.assertEqual(schedule, RetrySchedule(policy=schedule.policy, steps=()))
        self.assertEqual(schedule.total_delay, 0.0)
        self.assertEqual(schedule.worst_case_total, 0.0)
        self.assertTrue(schedule.within_budget)
        self.assertIsNone(schedule.first_over_budget)

    def test_boundary_values(self) -> None:
        zero = compute_schedule(RetryPolicy(base_delay=0, max_delay=0, max_attempts=3, jitter=1))
        self.assertEqual([(s.low, s.delay, s.high) for s in zero.steps], [(0.0, 0.0, 0.0)] * 3)
        flat = compute_schedule(RetryPolicy(base_delay=2, max_delay=2, max_attempts=3, multiplier=1, jitter=1))
        self.assertEqual([(s.low, s.delay, s.high) for s in flat.steps], [(0.0, 2.0, 2.0)] * 3)

    def test_many_attempts_do_not_overflow(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=60, max_attempts=2000, multiplier=10))
        self.assertEqual(schedule.steps[-1].delay, 60.0)
        self.assertEqual(len(schedule.steps), 2000)

    def test_rejects_non_policy(self) -> None:
        for value in (None, {"base_delay": 1}, "policy"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                compute_schedule(value)


class TestBudget(unittest.TestCase):
    def test_no_budget_is_always_within(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=8, max_attempts=5))
        self.assertTrue(schedule.within_budget)
        self.assertIsNone(schedule.first_over_budget)

    def test_budget_exactly_met(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, max_attempts=4, jitter=0.5, budget=12.5))
        self.assertTrue(schedule.within_budget)
        self.assertIsNone(schedule.first_over_budget)

    def test_budget_uses_worst_case_jitter(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, max_attempts=4, jitter=0.5, budget=11))
        self.assertEqual(schedule.total_delay, 11.0)
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.first_over_budget, 4)

    def test_first_over_budget_reports_earliest_attempt(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay=1, max_delay=4, max_attempts=4, budget=2))
        self.assertFalse(schedule.within_budget)
        self.assertEqual(schedule.first_over_budget, 2)


class TestPolicyValidation(unittest.TestCase):
    def test_normalises_numbers_to_float(self) -> None:
        policy = RetryPolicy(base_delay=1, max_delay=5, max_attempts=2, multiplier=2, jitter=0, budget=10)
        self.assertEqual((policy.base_delay, policy.max_delay, policy.multiplier), (1.0, 5.0, 2.0))
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.budget, float)

    def test_rejects_invalid_values(self) -> None:
        valid = {"base_delay": 1, "max_delay": 10, "max_attempts": 3}
        cases = [
            ({"base_delay": -0.1}, "base_delay must be >= 0"),
            ({"base_delay": "1"}, "base_delay must be a number"),
            ({"base_delay": True}, "base_delay must be a number"),
            ({"base_delay": float("nan")}, "base_delay must be finite"),
            ({"max_delay": float("inf")}, "max_delay must be finite"),
            ({"max_delay": 0.5}, "max_delay (0.5) must be >= base_delay"),
            ({"max_attempts": -1}, "max_attempts must be >= 0"),
            ({"max_attempts": 2.0}, "max_attempts must be an int"),
            ({"max_attempts": False}, "max_attempts must be an int"),
            ({"multiplier": 0.5}, "multiplier must be >= 1"),
            ({"multiplier": None}, "multiplier must be a number"),
            ({"jitter": -0.1}, "jitter must be >= 0"),
            ({"jitter": 1.5}, "jitter must be <= 1"),
            ({"budget": -1}, "budget must be >= 0"),
            ({"budget": "10"}, "budget must be a number"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(RetryScheduleError) as ctx:
                    RetryPolicy(**{**valid, **overrides})
                self.assertIn(message, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_policy(self) -> None:
        record = {"base_delay": 0.5, "max_delay": 4, "max_attempts": 3, "jitter": 0.25, "budget": 9}
        self.assertEqual(
            policy_from_mapping(record),
            RetryPolicy(base_delay=0.5, max_delay=4, max_attempts=3, jitter=0.25, budget=9),
        )

    def test_rejects_malformed_records(self) -> None:
        cases = [
            (None, "policy record must be a mapping"),
            ([("base_delay", 1)], "policy record must be a mapping"),
            ({}, "missing policy field(s): base_delay, max_delay, max_attempts"),
            ({"base_delay": 1, "max_delay": 2}, "missing policy field(s): max_attempts"),
            (
                {"base_delay": 1, "max_delay": 2, "max_attempts": 1, "zeta": 1, "alpha": 2},
                "unknown policy field(s): alpha, zeta",
            ),
            ({"base_delay": 1, "max_delay": 2, "max_attempts": "3"}, "max_attempts must be an int"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaises(RetryScheduleError) as ctx:
                    policy_from_mapping(record)
                self.assertIn(message, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
