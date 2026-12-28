import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_066 import (
    RetryDelay,
    RetryPolicy,
    RetrySchedule,
    RetryScheduleError,
    compute_schedule,
    policy_from_record,
)


def delays(schedule: RetrySchedule) -> list[tuple[int, float, float, float]]:
    return [(d.attempt, d.delay_s, d.min_delay_s, d.max_delay_s) for d in schedule.delays]


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_capped(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=5, max_attempts=5))
        self.assertEqual([d.delay_s for d in schedule.delays], [1.0, 2.0, 4.0, 5.0, 5.0])
        self.assertEqual([d.attempt for d in schedule.delays], [1, 2, 3, 4, 5])
        self.assertEqual(schedule.total_delay_s, 17.0)

    def test_custom_multiplier(self) -> None:
        policy = RetryPolicy(base_delay_s=0.5, max_delay_s=100, max_attempts=4, multiplier=3)
        self.assertEqual([d.delay_s for d in compute_schedule(policy).delays], [0.5, 1.5, 4.5, 13.5])

    def test_multiplier_one_is_constant(self) -> None:
        policy = RetryPolicy(base_delay_s=2, max_delay_s=2, max_attempts=3, multiplier=1)
        self.assertEqual([d.delay_s for d in compute_schedule(policy).delays], [2.0, 2.0, 2.0])

    def test_jitter_bounds_respect_cap(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=4, max_attempts=4, jitter=0.5)
        self.assertEqual(
            delays(compute_schedule(policy)),
            [(1, 1.0, 0.5, 1.5), (2, 2.0, 1.0, 3.0), (3, 4.0, 2.0, 4.0), (4, 4.0, 2.0, 4.0)],
        )

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=10, max_attempts=2, jitter=1)
        self.assertEqual(delays(compute_schedule(policy)), [(1, 1.0, 0.0, 2.0), (2, 2.0, 0.0, 4.0)])

    def test_no_jitter_bounds_equal_delay(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=8, max_attempts=3))
        for d in schedule.delays:
            self.assertEqual(d.min_delay_s, d.delay_s)
            self.assertEqual(d.max_delay_s, d.delay_s)

    def test_totals(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=4, max_attempts=3, jitter=0.25)
        schedule = compute_schedule(policy)
        self.assertEqual(schedule.total_delay_s, 7.0)
        self.assertEqual(schedule.total_min_delay_s, 5.25)
        self.assertEqual(schedule.total_max_delay_s, 1.25 + 2.5 + 4.0)

    def test_zero_attempts_is_empty(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, max_delay_s=2, max_attempts=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total_delay_s, 0.0)
        self.assertEqual(schedule.total_max_delay_s, 0.0)
        self.assertTrue(schedule.within_budget)

    def test_zero_base_delay(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=0, max_delay_s=0, max_attempts=3))
        self.assertEqual(delays(schedule), [(n, 0.0, 0.0, 0.0) for n in (1, 2, 3)])

    def test_huge_attempt_count_does_not_overflow(self) -> None:
        policy = RetryPolicy(base_delay_s=1, max_delay_s=60, max_attempts=5000, multiplier=10)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule.delays), 5000)
        self.assertEqual(schedule.delays[-1].delay_s, 60.0)
        self.assertTrue(math.isfinite(schedule.total_max_delay_s))

    def test_deterministic_and_frozen(self) -> None:
        policy = RetryPolicy(base_delay_s=0.1, max_delay_s=3, max_attempts=6, jitter=0.2, budget_s=9)
        first = compute_schedule(policy)
        self.assertEqual(first, compute_schedule(policy))
        self.assertIsInstance(first.delays[0], RetryDelay)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.budget_s = 1  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.jitter = 0.5  # type: ignore[misc]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            compute_schedule({"base_delay_s": 1})  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a RetryPolicy, got dict")


class TestBudget(unittest.TestCase):
    def schedule(self, budget: float | None, jitter: float = 0.0) -> RetrySchedule:
        policy = RetryPolicy(
            base_delay_s=1, max_delay_s=4, max_attempts=3, jitter=jitter, budget_s=budget
        )
        return compute_schedule(policy)

    def test_no_budget_always_within(self) -> None:
        self.assertTrue(self.schedule(None).within_budget)

    def test_exact_budget_is_within(self) -> None:
        self.assertTrue(self.schedule(7).within_budget)

    def test_over_budget(self) -> None:
        self.assertFalse(self.schedule(6.999).within_budget)

    def test_budget_uses_worst_case_jitter(self) -> None:
        self.assertFalse(self.schedule(7, jitter=0.25).within_budget)
        self.assertTrue(self.schedule(7.75, jitter=0.25).within_budget)

    def test_zero_budget(self) -> None:
        self.assertFalse(self.schedule(0).within_budget)
        empty = RetryPolicy(base_delay_s=1, max_delay_s=1, max_attempts=0, budget_s=0)
        self.assertTrue(compute_schedule(empty).within_budget)


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **overrides: object) -> None:
        kwargs: dict[str, object] = {"base_delay_s": 1, "max_delay_s": 10, "max_attempts": 3}
        kwargs.update(overrides)
        with self.assertRaises(RetryScheduleError) as ctx:
            RetryPolicy(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_negative_base_delay(self) -> None:
        self.assert_invalid("base_delay_s must be >= 0, got -1", base_delay_s=-1)

    def test_non_numeric_delay(self) -> None:
        self.assert_invalid("base_delay_s must be a number, got str", base_delay_s="1")
        self.assert_invalid("max_delay_s must be a number, got NoneType", max_delay_s=None)

    def test_bool_is_not_a_number(self) -> None:
        self.assert_invalid("base_delay_s must be a number, got bool", base_delay_s=True)
        self.assert_invalid("max_attempts must be an int, got bool", max_attempts=True)

    def test_non_finite(self) -> None:
        self.assert_invalid("max_delay_s must be finite, got inf", max_delay_s=math.inf)
        self.assert_invalid("jitter must be finite, got nan", jitter=math.nan)

    def test_cap_below_base(self) -> None:
        self.assert_invalid("max_delay_s (0.5) must be >= base_delay_s (1)", max_delay_s=0.5)

    def test_max_attempts(self) -> None:
        self.assert_invalid("max_attempts must be an int, got float", max_attempts=2.0)
        self.assert_invalid("max_attempts must be >= 0, got -1", max_attempts=-1)

    def test_multiplier_below_one(self) -> None:
        self.assert_invalid("multiplier must be >= 1, got 0.5", multiplier=0.5)

    def test_jitter_out_of_range(self) -> None:
        self.assert_invalid("jitter must be >= 0, got -0.1", jitter=-0.1)
        self.assert_invalid("jitter must be <= 1, got 1.5", jitter=1.5)

    def test_budget(self) -> None:
        self.assert_invalid("budget_s must be >= 0, got -5", budget_s=-5)
        self.assert_invalid("budget_s must be a number, got str", budget_s="5")


class TestPolicyFromRecord(unittest.TestCase):
    def test_minimal_record_uses_defaults(self) -> None:
        policy = policy_from_record({"base_delay_s": 1, "max_delay_s": 4, "max_attempts": 2})
        self.assertEqual(policy, RetryPolicy(1, 4, 2))
        self.assertEqual((policy.multiplier, policy.jitter, policy.budget_s), (2.0, 0.0, None))

    def test_full_record(self) -> None:
        record = {
            "base_delay_s": 0.5,
            "max_delay_s": 8,
            "max_attempts": 4,
            "multiplier": 3,
            "jitter": 0.1,
            "budget_s": 30,
        }
        self.assertEqual(policy_from_record(record), RetryPolicy(**record))  # type: ignore[arg-type]

    def assert_malformed(self, record: object, message: str) -> None:
        with self.assertRaises(RetryScheduleError) as ctx:
            policy_from_record(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)

    def test_empty_record(self) -> None:
        self.assert_malformed({}, "missing record keys: base_delay_s, max_delay_s, max_attempts")

    def test_missing_keys(self) -> None:
        self.assert_malformed({"base_delay_s": 1}, "missing record keys: max_delay_s, max_attempts")

    def test_unknown_keys_sorted(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": 1, "zeta": 1, 7: 2}
        self.assert_malformed(record, "unknown record keys: 7, zeta")

    def test_not_a_mapping(self) -> None:
        self.assert_malformed([("base_delay_s", 1)], "record must be a mapping, got list")

    def test_bad_value_type(self) -> None:
        record = {"base_delay_s": 1, "max_delay_s": 2, "max_attempts": "3"}
        self.assert_malformed(record, "max_attempts must be an int, got str")


if __name__ == "__main__":
    unittest.main()
