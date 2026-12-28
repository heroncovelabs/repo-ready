import dataclasses
import math
import unittest

from repo_ready.d28a_retry_schedule_006 import (
    BudgetCheck,
    RetryPolicy,
    RetryScheduleError,
    ScheduledRetry,
    check_budget,
    compute_schedule,
    total_delay,
)


def delays(schedule):
    return [entry.delay for entry in schedule]


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self):
        policy = RetryPolicy(max_retries=3, base_delay=1.0)
        self.assertEqual(policy.multiplier, 2.0)
        self.assertEqual(policy.max_delay, math.inf)
        self.assertEqual(policy.jitter_ratio, 0.0)
        self.assertIsNone(policy.total_budget)

    def test_values_normalised_to_float(self):
        policy = RetryPolicy(max_retries=2, base_delay=1, multiplier=2, max_delay=5)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)

    def test_frozen(self):
        policy = RetryPolicy(max_retries=1, base_delay=1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.max_retries = 9  # type: ignore[misc]

    def test_rejects_bool_as_integer(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be an integer"):
            RetryPolicy(max_retries=True, base_delay=1.0)

    def test_rejects_float_retry_count(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be an integer"):
            RetryPolicy(max_retries=2.0, base_delay=1.0)

    def test_rejects_negative_retry_count(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be >= 0"):
            RetryPolicy(max_retries=-1, base_delay=1.0)

    def test_zero_retries_allowed(self):
        self.assertEqual(compute_schedule(RetryPolicy(max_retries=0, base_delay=1.0)), ())

    def test_rejects_bool_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be a real number"):
            RetryPolicy(max_retries=1, base_delay=True)

    def test_rejects_string_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be a real number"):
            RetryPolicy(max_retries=1, base_delay="1")  # type: ignore[arg-type]

    def test_rejects_none_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be a real number"):
            RetryPolicy(max_retries=1, base_delay=None)  # type: ignore[arg-type]

    def test_rejects_nan_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be finite"):
            RetryPolicy(max_retries=1, base_delay=math.nan)

    def test_rejects_infinite_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be finite"):
            RetryPolicy(max_retries=1, base_delay=math.inf)

    def test_rejects_negative_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be >= 0"):
            RetryPolicy(max_retries=1, base_delay=-0.1)

    def test_zero_base_delay_allowed(self):
        schedule = compute_schedule(RetryPolicy(max_retries=3, base_delay=0.0))
        self.assertEqual(delays(schedule), [0.0, 0.0, 0.0])

    def test_rejects_multiplier_below_one(self):
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1"):
            RetryPolicy(max_retries=1, base_delay=1.0, multiplier=0.9)

    def test_multiplier_exactly_one_allowed(self):
        schedule = compute_schedule(RetryPolicy(max_retries=3, base_delay=2.0, multiplier=1.0))
        self.assertEqual(delays(schedule), [2.0, 2.0, 2.0])

    def test_rejects_nan_multiplier(self):
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be finite"):
            RetryPolicy(max_retries=1, base_delay=1.0, multiplier=math.nan)

    def test_rejects_bool_max_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay must be a real number"):
            RetryPolicy(max_retries=1, base_delay=1.0, max_delay=True)

    def test_rejects_nan_max_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay must not be NaN"):
            RetryPolicy(max_retries=1, base_delay=1.0, max_delay=math.nan)

    def test_rejects_max_delay_below_base_delay(self):
        with self.assertRaisesRegex(RetryScheduleError, "max_delay .* must be >= base_delay"):
            RetryPolicy(max_retries=1, base_delay=5.0, max_delay=4.0)

    def test_max_delay_equal_to_base_delay_allowed(self):
        schedule = compute_schedule(RetryPolicy(max_retries=2, base_delay=5.0, max_delay=5.0))
        self.assertEqual(delays(schedule), [5.0, 5.0])

    def test_rejects_negative_jitter(self):
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be within"):
            RetryPolicy(max_retries=1, base_delay=1.0, jitter_ratio=-0.01)

    def test_rejects_jitter_above_one(self):
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be within"):
            RetryPolicy(max_retries=1, base_delay=1.0, jitter_ratio=1.01)

    def test_jitter_boundaries_allowed(self):
        RetryPolicy(max_retries=1, base_delay=1.0, jitter_ratio=0.0)
        RetryPolicy(max_retries=1, base_delay=1.0, jitter_ratio=1.0)

    def test_rejects_bool_jitter(self):
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be a real number"):
            RetryPolicy(max_retries=1, base_delay=1.0, jitter_ratio=False)

    def test_rejects_negative_budget(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget must be >= 0"):
            RetryPolicy(max_retries=1, base_delay=1.0, total_budget=-1.0)

    def test_rejects_nan_budget(self):
        with self.assertRaisesRegex(RetryScheduleError, "total_budget must be finite"):
            RetryPolicy(max_retries=1, base_delay=1.0, total_budget=math.nan)

    def test_zero_budget_allowed(self):
        self.assertEqual(
            compute_schedule(RetryPolicy(max_retries=3, base_delay=1.0, total_budget=0.0)), ()
        )


class TestComputeScheduleHappyPath(unittest.TestCase):
    def test_pure_exponential_without_cap(self):
        schedule = compute_schedule(RetryPolicy(max_retries=4, base_delay=1.0))
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0, 8.0])

    def test_custom_multiplier(self):
        schedule = compute_schedule(RetryPolicy(max_retries=3, base_delay=0.5, multiplier=3.0))
        self.assertEqual(delays(schedule), [0.5, 1.5, 4.5])

    def test_cap_applies_to_nominal_delay(self):
        schedule = compute_schedule(RetryPolicy(max_retries=5, base_delay=1.0, max_delay=5.0))
        self.assertEqual([entry.nominal for entry in schedule], [1.0, 2.0, 4.0, 5.0, 5.0])
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0, 5.0, 5.0])

    def test_indices_are_one_based_and_sequential(self):
        schedule = compute_schedule(RetryPolicy(max_retries=4, base_delay=1.0))
        self.assertEqual([entry.index for entry in schedule], [1, 2, 3, 4])

    def test_entries_are_scheduled_retry_instances(self):
        schedule = compute_schedule(RetryPolicy(max_retries=1, base_delay=1.0))
        self.assertIsInstance(schedule[0], ScheduledRetry)

    def test_no_jitter_bounds_collapse_to_nominal(self):
        for entry in compute_schedule(RetryPolicy(max_retries=3, base_delay=2.0)):
            self.assertEqual(entry.lower, entry.nominal)
            self.assertEqual(entry.upper, entry.nominal)
            self.assertEqual(entry.delay, entry.nominal)

    def test_default_fraction_is_midpoint_of_jitter(self):
        schedule = compute_schedule(RetryPolicy(max_retries=1, base_delay=10.0, jitter_ratio=0.2))
        entry = schedule[0]
        self.assertAlmostEqual(entry.lower, 8.0)
        self.assertAlmostEqual(entry.upper, 12.0)
        self.assertAlmostEqual(entry.delay, 10.0)

    def test_schedule_is_deterministic(self):
        policy = RetryPolicy(max_retries=6, base_delay=0.3, jitter_ratio=0.25, max_delay=4.0)
        fractions = [0.0, 1.0, 0.25, 0.75]
        self.assertEqual(
            compute_schedule(policy, fractions), compute_schedule(policy, fractions)
        )

    def test_returns_tuple(self):
        self.assertIsInstance(compute_schedule(RetryPolicy(max_retries=2, base_delay=1.0)), tuple)


class TestJitter(unittest.TestCase):
    def test_bounds_are_symmetric_around_nominal(self):
        schedule = compute_schedule(RetryPolicy(max_retries=2, base_delay=1.0, jitter_ratio=0.5))
        self.assertAlmostEqual(schedule[0].lower, 0.5)
        self.assertAlmostEqual(schedule[0].upper, 1.5)
        self.assertAlmostEqual(schedule[1].lower, 1.0)
        self.assertAlmostEqual(schedule[1].upper, 3.0)

    def test_fraction_zero_selects_lower_bound(self):
        schedule = compute_schedule(
            RetryPolicy(max_retries=1, base_delay=4.0, jitter_ratio=0.5), [0.0]
        )
        self.assertEqual(schedule[0].delay, schedule[0].lower)

    def test_fraction_one_selects_upper_bound(self):
        schedule = compute_schedule(
            RetryPolicy(max_retries=1, base_delay=4.0, jitter_ratio=0.5), [1.0]
        )
        self.assertEqual(schedule[0].delay, schedule[0].upper)

    def test_fractions_assigned_per_retry_in_order(self):
        schedule = compute_schedule(
            RetryPolicy(max_retries=3, base_delay=10.0, jitter_ratio=0.1), [0.0, 1.0]
        )
        self.assertAlmostEqual(schedule[0].delay, 9.0)
        self.assertAlmostEqual(schedule[1].delay, 22.0)
        # Missing fraction falls back to the midpoint.
        self.assertAlmostEqual(schedule[2].delay, 40.0)

    def test_every_delay_within_its_bounds(self):
        policy = RetryPolicy(max_retries=8, base_delay=0.7, multiplier=1.7, max_delay=9.0, jitter_ratio=0.4)
        fractions = [0.0, 0.1, 0.9, 1.0, 0.5, 0.33, 0.66, 0.2]
        for entry in compute_schedule(policy, fractions):
            self.assertLessEqual(entry.lower, entry.delay)
            self.assertLessEqual(entry.delay, entry.upper)

    def test_bounds_never_exceed_max_delay(self):
        policy = RetryPolicy(max_retries=4, base_delay=1.0, max_delay=4.0, jitter_ratio=1.0)
        for entry in compute_schedule(policy, [1.0, 1.0, 1.0, 1.0]):
            self.assertLessEqual(entry.upper, 4.0)

    def test_lower_bound_never_negative(self):
        policy = RetryPolicy(max_retries=2, base_delay=1.0, jitter_ratio=1.0)
        for entry in compute_schedule(policy, [0.0, 0.0]):
            self.assertGreaterEqual(entry.lower, 0.0)
            self.assertEqual(entry.delay, 0.0)

    def test_full_jitter_upper_is_double_nominal_without_cap(self):
        schedule = compute_schedule(RetryPolicy(max_retries=1, base_delay=3.0, jitter_ratio=1.0))
        self.assertAlmostEqual(schedule[0].upper, 6.0)

    def test_fraction_rejects_out_of_range(self):
        policy = RetryPolicy(max_retries=2, base_delay=1.0, jitter_ratio=0.5)
        with self.assertRaisesRegex(RetryScheduleError, r"fractions\[0\] must be within"):
            compute_schedule(policy, [1.5])
        with self.assertRaisesRegex(RetryScheduleError, r"fractions\[1\] must be within"):
            compute_schedule(policy, [0.5, -0.1])

    def test_fraction_rejects_bool(self):
        policy = RetryPolicy(max_retries=1, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, r"fractions\[0\] must be a real number"):
            compute_schedule(policy, [True])

    def test_fraction_rejects_nan(self):
        policy = RetryPolicy(max_retries=1, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, r"fractions\[0\] must be finite"):
            compute_schedule(policy, [math.nan])

    def test_fraction_rejects_non_number(self):
        policy = RetryPolicy(max_retries=1, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, r"fractions\[0\] must be a real number"):
            compute_schedule(policy, ["0.5"])

    def test_too_many_fractions_rejected(self):
        policy = RetryPolicy(max_retries=2, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, "got 3 fractions for 2 retries"):
            compute_schedule(policy, [0.1, 0.2, 0.3])

    def test_fractions_must_be_sequence(self):
        policy = RetryPolicy(max_retries=2, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, "must be a sequence"):
            compute_schedule(policy, 0.5)  # type: ignore[arg-type]

    def test_fractions_reject_string(self):
        policy = RetryPolicy(max_retries=2, base_delay=1.0)
        with self.assertRaisesRegex(RetryScheduleError, "must be a sequence"):
            compute_schedule(policy, "0.5")  # type: ignore[arg-type]

    def test_empty_fractions_use_midpoint(self):
        policy = RetryPolicy(max_retries=1, base_delay=2.0, jitter_ratio=0.5)
        self.assertEqual(compute_schedule(policy, []), compute_schedule(policy))


class TestBudget(unittest.TestCase):
    def test_no_budget_keeps_every_retry(self):
        self.assertEqual(len(compute_schedule(RetryPolicy(max_retries=10, base_delay=1.0))), 10)

    def test_schedule_truncated_before_exceeding_budget(self):
        # Delays 1, 2, 4, 8 -> cumulative 1, 3, 7, 15.
        policy = RetryPolicy(max_retries=4, base_delay=1.0, total_budget=7.0)
        schedule = compute_schedule(policy)
        self.assertEqual(delays(schedule), [1.0, 2.0, 4.0])

    def test_budget_exactly_equal_to_total_keeps_all(self):
        policy = RetryPolicy(max_retries=3, base_delay=1.0, total_budget=7.0)
        self.assertEqual(delays(compute_schedule(policy)), [1.0, 2.0, 4.0])

    def test_budget_just_below_total_drops_last(self):
        policy = RetryPolicy(max_retries=3, base_delay=1.0, total_budget=6.999)
        self.assertEqual(delays(compute_schedule(policy)), [1.0, 2.0])

    def test_budget_smaller_than_first_delay_yields_empty(self):
        policy = RetryPolicy(max_retries=3, base_delay=5.0, total_budget=4.0)
        self.assertEqual(compute_schedule(policy), ())

    def test_budget_applies_to_chosen_jittered_delays(self):
        policy = RetryPolicy(max_retries=2, base_delay=10.0, jitter_ratio=0.5, total_budget=9.0)
        # Lower bound 5.0 fits; midpoint would be 10.0 which does not.
        low = compute_schedule(policy, [0.0])
        self.assertEqual(delays(low), [5.0])
        # Upper bound 15.0 exceeds the budget, so no retry is scheduled.
        self.assertEqual(compute_schedule(policy, [1.0]), ())

    def test_budget_result_never_exceeds_budget(self):
        policy = RetryPolicy(max_retries=20, base_delay=0.1, multiplier=1.5, total_budget=12.0)
        schedule = compute_schedule(policy)
        self.assertLessEqual(total_delay(schedule), 12.0)
        self.assertGreater(len(schedule), 0)

    def test_zero_delays_never_truncated_by_budget(self):
        policy = RetryPolicy(max_retries=5, base_delay=0.0, total_budget=0.0)
        self.assertEqual(len(compute_schedule(policy)), 5)


class TestTotalDelayAndCheckBudget(unittest.TestCase):
    def setUp(self):
        self.schedule = compute_schedule(RetryPolicy(max_retries=3, base_delay=1.0))  # 1, 2, 4

    def test_total_delay_sums_chosen_delays(self):
        self.assertAlmostEqual(total_delay(self.schedule), 7.0)

    def test_total_delay_of_empty_is_zero(self):
        self.assertEqual(total_delay(()), 0.0)

    def test_total_delay_of_list_accepted(self):
        self.assertAlmostEqual(total_delay(list(self.schedule)), 7.0)

    def test_total_delay_rejects_non_entries(self):
        with self.assertRaisesRegex(RetryScheduleError, r"schedule\[1\] must be a ScheduledRetry"):
            total_delay([self.schedule[0], 2.0])  # type: ignore[list-item]

    def test_check_budget_within(self):
        result = check_budget(self.schedule, 7.0)
        self.assertEqual(result, BudgetCheck(total_delay=7.0, budget=7.0, within_budget=True))

    def test_check_budget_over(self):
        result = check_budget(self.schedule, 6.5)
        self.assertFalse(result.within_budget)
        self.assertAlmostEqual(result.total_delay, 7.0)

    def test_check_budget_none_is_unbounded(self):
        result = check_budget(self.schedule, None)
        self.assertIsNone(result.budget)
        self.assertTrue(result.within_budget)

    def test_check_budget_empty_schedule_within_zero_budget(self):
        self.assertTrue(check_budget((), 0.0).within_budget)

    def test_check_budget_rejects_negative(self):
        with self.assertRaisesRegex(RetryScheduleError, "budget must be >= 0"):
            check_budget(self.schedule, -1.0)

    def test_check_budget_rejects_nan(self):
        with self.assertRaisesRegex(RetryScheduleError, "budget must be finite"):
            check_budget(self.schedule, math.nan)

    def test_check_budget_rejects_bool(self):
        with self.assertRaisesRegex(RetryScheduleError, "budget must be a real number"):
            check_budget(self.schedule, True)

    def test_check_budget_propagates_bad_entries(self):
        with self.assertRaises(RetryScheduleError):
            check_budget(["x"], 1.0)  # type: ignore[list-item]


class TestComputeScheduleErrors(unittest.TestCase):
    def test_rejects_non_policy(self):
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            compute_schedule({"max_retries": 1})  # type: ignore[arg-type]

    def test_rejects_none_policy(self):
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy"):
            compute_schedule(None)  # type: ignore[arg-type]

    def test_overflow_with_unbounded_cap_is_clear_error(self):
        policy = RetryPolicy(max_retries=2000, base_delay=1.0, multiplier=2.0)
        with self.assertRaisesRegex(RetryScheduleError, "overflows a float"):
            compute_schedule(policy)

    def test_overflow_capped_by_max_delay_is_fine(self):
        policy = RetryPolicy(max_retries=2000, base_delay=1.0, multiplier=2.0, max_delay=30.0)
        schedule = compute_schedule(policy)
        self.assertEqual(len(schedule), 2000)
        self.assertEqual(schedule[-1].delay, 30.0)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class TestOrderingAndBoundaries(unittest.TestCase):
    def test_nominal_delays_non_decreasing(self):
        schedule = compute_schedule(RetryPolicy(max_retries=12, base_delay=0.2, multiplier=1.3, max_delay=5.0))
        nominals = [entry.nominal for entry in schedule]
        self.assertEqual(nominals, sorted(nominals))

    def test_indices_strictly_increasing(self):
        schedule = compute_schedule(RetryPolicy(max_retries=5, base_delay=1.0, total_budget=100.0))
        self.assertEqual([entry.index for entry in schedule], list(range(1, 6)))

    def test_one_retry_boundary(self):
        schedule = compute_schedule(RetryPolicy(max_retries=1, base_delay=0.25))
        self.assertEqual(schedule, (ScheduledRetry(1, 0.25, 0.25, 0.25, 0.25),))

    def test_large_multiplier_hits_cap_immediately(self):
        schedule = compute_schedule(RetryPolicy(max_retries=3, base_delay=1.0, multiplier=1000.0, max_delay=7.0))
        self.assertEqual(delays(schedule), [1.0, 7.0, 7.0])

    def test_identical_policies_compare_equal(self):
        a = RetryPolicy(max_retries=2, base_delay=1.0, jitter_ratio=0.1)
        b = RetryPolicy(max_retries=2, base_delay=1.0, jitter_ratio=0.1)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))


if __name__ == "__main__":
    unittest.main()
