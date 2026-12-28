import math
import unittest

from repo_ready.d28a_retry_schedule_186 import (
    MAX_ATTEMPTS_LIMIT,
    BudgetCheck,
    RetryDelay,
    RetryPolicy,
    RetryScheduleError,
    apply_jitter,
    build_schedule,
    capped_delay,
    check_budget,
    jitter_bounds,
    policy_from_mapping,
)


def policy(**overrides) -> RetryPolicy:
    values = dict(
        base_delay_s=1.0,
        max_delay_s=10.0,
        multiplier=2.0,
        max_attempts=6,
        jitter_ratio=0.0,
        total_budget_s=None,
    )
    values.update(overrides)
    return RetryPolicy(**values)


class TestCappedDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        p = policy(max_delay_s=1000.0)
        self.assertEqual([capped_delay(p, n) for n in range(1, 6)], [1.0, 2.0, 4.0, 8.0, 16.0])

    def test_capped_at_max_delay(self) -> None:
        p = policy()
        self.assertEqual(capped_delay(p, 4), 8.0)
        self.assertEqual(capped_delay(p, 5), 10.0)

    def test_multiplier_one_is_constant(self) -> None:
        p = policy(multiplier=1.0)
        self.assertEqual({capped_delay(p, n) for n in range(1, 6)}, {1.0})

    def test_huge_attempt_count_overflow_is_capped(self) -> None:
        p = policy(multiplier=10.0, max_attempts=MAX_ATTEMPTS_LIMIT, max_delay_s=5.0)
        self.assertEqual(capped_delay(p, MAX_ATTEMPTS_LIMIT - 1), 5.0)

    def test_zero_base_delay(self) -> None:
        p = policy(base_delay_s=0.0)
        self.assertEqual(capped_delay(p, 3), 0.0)

    def test_base_equal_to_max(self) -> None:
        p = policy(base_delay_s=10.0, max_delay_s=10.0)
        self.assertEqual(capped_delay(p, 1), 10.0)

    def test_attempt_below_range_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be between"):
            capped_delay(policy(), 0)

    def test_attempt_at_or_above_max_attempts_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be between"):
            capped_delay(policy(max_attempts=3), 3)

    def test_attempt_must_be_int(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be an integer"):
            capped_delay(policy(), 1.0)  # type: ignore[arg-type]

    def test_attempt_bool_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "attempt must be an integer"):
            capped_delay(policy(), True)  # type: ignore[arg-type]


class TestJitter(unittest.TestCase):
    def test_bounds_symmetric(self) -> None:
        p = policy(jitter_ratio=0.5)
        self.assertEqual(jitter_bounds(p, 4.0), (2.0, 6.0))

    def test_bounds_capped_at_max(self) -> None:
        p = policy(jitter_ratio=0.5)
        self.assertEqual(jitter_bounds(p, 8.0), (4.0, 10.0))

    def test_zero_jitter_collapses_bounds(self) -> None:
        p = policy(jitter_ratio=0.0)
        self.assertEqual(jitter_bounds(p, 4.0), (4.0, 4.0))

    def test_full_jitter_lower_bound_zero(self) -> None:
        p = policy(jitter_ratio=1.0)
        self.assertEqual(jitter_bounds(p, 4.0), (0.0, 8.0))

    def test_apply_jitter_endpoints_and_midpoint(self) -> None:
        p = policy(jitter_ratio=0.5)
        self.assertEqual(apply_jitter(p, 4.0, 0.0), 2.0)
        self.assertEqual(apply_jitter(p, 4.0, 1.0), 6.0)
        self.assertEqual(apply_jitter(p, 4.0, 0.5), 4.0)

    def test_apply_jitter_is_deterministic(self) -> None:
        p = policy(jitter_ratio=0.25)
        self.assertEqual(apply_jitter(p, 4.0, 0.3), apply_jitter(p, 4.0, 0.3))

    def test_apply_jitter_stays_within_bounds(self) -> None:
        p = policy(jitter_ratio=0.3)
        low, high = jitter_bounds(p, 6.0)
        for i in range(11):
            value = apply_jitter(p, 6.0, i / 10)
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_apply_jitter_unit_out_of_range_rejected(self) -> None:
        p = policy(jitter_ratio=0.5)
        with self.assertRaisesRegex(RetryScheduleError, "unit must be within"):
            apply_jitter(p, 4.0, 1.5)
        with self.assertRaisesRegex(RetryScheduleError, "unit must be within"):
            apply_jitter(p, 4.0, -0.1)

    def test_apply_jitter_unit_non_finite_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unit must be finite"):
            apply_jitter(policy(), 4.0, math.nan)

    def test_jitter_bounds_negative_nominal_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "nominal_s must be non-negative"):
            jitter_bounds(policy(), -1.0)


class TestBuildSchedule(unittest.TestCase):
    def test_happy_path_values(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.0))
        self.assertEqual([d.nominal_s for d in s.delays], [1.0, 2.0, 4.0, 8.0, 10.0])
        self.assertEqual(s.total_nominal_s, 25.0)
        self.assertEqual(s.total_min_s, 25.0)
        self.assertEqual(s.total_max_s, 25.0)

    def test_totals_with_jitter(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.5))
        self.assertEqual(s.total_nominal_s, 25.0)
        self.assertEqual(s.total_min_s, 12.5)
        self.assertEqual(s.total_max_s, 30.5)  # 1.5 + 3 + 6 + 10 + 10 (capped)

    def test_delays_in_attempt_order(self) -> None:
        s = build_schedule(policy())
        self.assertEqual([d.attempt for d in s.delays], [1, 2, 3, 4, 5])
        self.assertIsInstance(s.delays[0], RetryDelay)

    def test_single_attempt_yields_empty_schedule(self) -> None:
        s = build_schedule(policy(max_attempts=1))
        self.assertEqual(s.delays, ())
        self.assertEqual(s.total_nominal_s, 0.0)
        self.assertEqual(s.total_max_s, 0.0)

    def test_two_attempts_yields_single_delay(self) -> None:
        s = build_schedule(policy(max_attempts=2))
        self.assertEqual(len(s.delays), 1)
        self.assertEqual(s.delays[0].nominal_s, 1.0)

    def test_schedule_is_deterministic(self) -> None:
        p = policy(jitter_ratio=0.2)
        self.assertEqual(build_schedule(p), build_schedule(p))

    def test_schedule_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy"):
            build_schedule({"base_delay_s": 1})  # type: ignore[arg-type]

    def test_max_attempts_limit_produces_limit_minus_one_delays(self) -> None:
        s = build_schedule(policy(max_attempts=MAX_ATTEMPTS_LIMIT, max_delay_s=5.0))
        self.assertEqual(len(s.delays), MAX_ATTEMPTS_LIMIT - 1)


class TestCheckBudget(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = build_schedule(policy(jitter_ratio=0.0))  # total 25.0

    def test_within_budget(self) -> None:
        result = check_budget(self.schedule, 30.0)
        self.assertEqual(result, BudgetCheck(30.0, 25.0, True))

    def test_exact_budget_is_within(self) -> None:
        self.assertTrue(check_budget(self.schedule, 25.0).within_budget)

    def test_over_budget(self) -> None:
        result = check_budget(self.schedule, 24.999)
        self.assertFalse(result.within_budget)
        self.assertEqual(result.worst_case_s, 25.0)

    def test_zero_budget_with_empty_schedule(self) -> None:
        empty = build_schedule(policy(max_attempts=1))
        self.assertTrue(check_budget(empty, 0.0).within_budget)

    def test_zero_budget_with_nonempty_schedule(self) -> None:
        self.assertFalse(check_budget(self.schedule, 0.0).within_budget)

    def test_none_budget_always_within(self) -> None:
        result = check_budget(self.schedule, None)
        self.assertIsNone(result.budget_s)
        self.assertTrue(result.within_budget)

    def test_worst_case_uses_max_jitter(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.5))
        self.assertTrue(check_budget(s, 30.5).within_budget)
        self.assertFalse(check_budget(s, 30.4).within_budget)

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be non-negative"):
            check_budget(self.schedule, -1.0)

    def test_nan_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be finite"):
            check_budget(self.schedule, math.nan)

    def test_infinite_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be finite"):
            check_budget(self.schedule, math.inf)

    def test_non_schedule_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule must be a RetrySchedule"):
            check_budget("nope", 1.0)  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_negative_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be non-negative"):
            policy(base_delay_s=-1.0)

    def test_negative_max_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be non-negative"):
            policy(max_delay_s=-1.0, base_delay_s=0.0)

    def test_base_above_max_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must not exceed max_delay_s"):
            policy(base_delay_s=11.0, max_delay_s=10.0)

    def test_nan_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be finite"):
            policy(base_delay_s=math.nan)

    def test_string_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a real number"):
            policy(base_delay_s="1")  # type: ignore[arg-type]

    def test_bool_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be a real number"):
            policy(base_delay_s=True)  # type: ignore[arg-type]

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1.0"):
            policy(multiplier=0.5)

    def test_multiplier_infinite_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be finite"):
            policy(multiplier=math.inf)

    def test_max_attempts_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be between"):
            policy(max_attempts=0)

    def test_max_attempts_above_limit_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be between"):
            policy(max_attempts=MAX_ATTEMPTS_LIMIT + 1)

    def test_max_attempts_float_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer"):
            policy(max_attempts=3.0)  # type: ignore[arg-type]

    def test_max_attempts_bool_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer"):
            policy(max_attempts=True)  # type: ignore[arg-type]

    def test_jitter_above_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be within"):
            policy(jitter_ratio=1.01)

    def test_jitter_negative_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be within"):
            policy(jitter_ratio=-0.01)

    def test_budget_negative_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "total_budget_s must be non-negative"):
            policy(total_budget_s=-5.0)

    def test_budget_none_accepted(self) -> None:
        self.assertIsNone(policy(total_budget_s=None).total_budget_s)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            policy(multiplier=0.0)

    def test_policy_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(Exception):
            p.base_delay_s = 2.0  # type: ignore[misc]


class TestPolicyFromMapping(unittest.TestCase):
    def valid(self, **extra) -> dict:
        record = {"base_delay_s": 1.0, "max_delay_s": 10.0, "multiplier": 2.0, "max_attempts": 4}
        record.update(extra)
        return record

    def test_happy_path_with_defaults(self) -> None:
        p = policy_from_mapping(self.valid())
        self.assertEqual(p.jitter_ratio, 0.0)
        self.assertIsNone(p.total_budget_s)
        self.assertEqual(p.max_attempts, 4)

    def test_optional_keys_used(self) -> None:
        p = policy_from_mapping(self.valid(jitter_ratio=0.1, total_budget_s=60))
        self.assertEqual(p.jitter_ratio, 0.1)
        self.assertEqual(p.total_budget_s, 60)

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy record must be a mapping"):
            policy_from_mapping([1, 2])  # type: ignore[arg-type]

    def test_unknown_keys_rejected_sorted(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "unknown policy keys: extra, zeta"):
            policy_from_mapping(self.valid(zeta=1, extra=2))

    def test_missing_keys_reported(self) -> None:
        record = self.valid()
        del record["multiplier"]
        del record["max_attempts"]
        with self.assertRaisesRegex(
            RetryScheduleError, "missing policy keys: multiplier, max_attempts"
        ):
            policy_from_mapping(record)

    def test_wrong_type_value_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an integer"):
            policy_from_mapping(self.valid(max_attempts="4"))

    def test_empty_mapping_reports_missing(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "missing policy keys"):
            policy_from_mapping({})


class TestRetryDelayRecord(unittest.TestCase):
    def test_delay_fields(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.5, max_attempts=2))
        d = s.delays[0]
        self.assertEqual((d.attempt, d.nominal_s, d.min_s, d.max_s), (1, 1.0, 0.5, 1.5))


if __name__ == "__main__":
    unittest.main()
