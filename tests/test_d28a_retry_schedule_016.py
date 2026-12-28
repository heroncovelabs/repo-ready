import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_016 import (
    BudgetCheck,
    RetryDelay,
    RetryPolicy,
    RetrySchedule,
    check_budget,
    compute_schedule,
)


def policy(**overrides) -> RetryPolicy:
    kwargs = {
        "base_delay_s": 1.0,
        "multiplier": 2.0,
        "max_delay_s": 10.0,
        "max_retries": 5,
        "jitter_ratio": 0.0,
    }
    kwargs.update(overrides)
    return RetryPolicy(**kwargs)


class TestComputeSchedule(unittest.TestCase):
    def test_exponential_growth_without_jitter(self) -> None:
        schedule = compute_schedule(policy(max_delay_s=100.0))
        self.assertEqual([d.nominal_s for d in schedule.delays], [1.0, 2.0, 4.0, 8.0, 16.0])
        for delay in schedule.delays:
            self.assertEqual(delay.min_s, delay.nominal_s)
            self.assertEqual(delay.max_s, delay.nominal_s)

    def test_delays_are_capped(self) -> None:
        schedule = compute_schedule(policy(max_retries=6))
        self.assertEqual([d.nominal_s for d in schedule.delays], [1.0, 2.0, 4.0, 8.0, 10.0, 10.0])

    def test_jitter_bounds(self) -> None:
        schedule = compute_schedule(policy(jitter_ratio=0.25, max_retries=3))
        first, second, third = schedule.delays
        self.assertEqual((first.min_s, first.max_s), (0.75, 1.25))
        self.assertEqual((second.min_s, second.max_s), (1.5, 2.5))
        self.assertEqual((third.min_s, third.max_s), (3.0, 5.0))

    def test_jitter_max_is_capped(self) -> None:
        schedule = compute_schedule(policy(jitter_ratio=0.5, max_retries=5))
        last = schedule.delays[-1]
        self.assertEqual(last.nominal_s, 10.0)
        self.assertEqual(last.min_s, 5.0)
        self.assertEqual(last.max_s, 10.0)

    def test_cumulative_and_totals(self) -> None:
        schedule = compute_schedule(policy(jitter_ratio=0.1, max_retries=4))
        self.assertEqual([d.cumulative_nominal_s for d in schedule.delays], [1.0, 3.0, 7.0, 15.0])
        self.assertEqual(schedule.total_nominal_s, 15.0)
        self.assertAlmostEqual(schedule.total_min_s, 13.5)
        self.assertAlmostEqual(schedule.total_max_s, 16.5)

    def test_indexes_are_ordered_and_one_based(self) -> None:
        schedule = compute_schedule(policy())
        self.assertEqual([d.index for d in schedule.delays], [1, 2, 3, 4, 5])

    def test_zero_retries_gives_empty_schedule(self) -> None:
        schedule = compute_schedule(policy(max_retries=0))
        self.assertEqual(schedule.delays, ())
        self.assertEqual(schedule.total_nominal_s, 0)
        self.assertEqual(schedule.total_min_s, 0)
        self.assertEqual(schedule.total_max_s, 0)

    def test_base_equal_to_cap(self) -> None:
        schedule = compute_schedule(policy(base_delay_s=5.0, max_delay_s=5.0, max_retries=3))
        self.assertEqual([d.nominal_s for d in schedule.delays], [5.0, 5.0, 5.0])

    def test_multiplier_of_one_is_constant(self) -> None:
        schedule = compute_schedule(policy(multiplier=1, max_retries=3))
        self.assertEqual([d.nominal_s for d in schedule.delays], [1.0, 1.0, 1.0])

    def test_huge_multiplier_and_retry_count_do_not_overflow(self) -> None:
        schedule = compute_schedule(policy(multiplier=1e300, max_retries=50))
        self.assertEqual(schedule.delays[-1].nominal_s, 10.0)
        self.assertEqual(len(schedule.delays), 50)

    def test_is_deterministic(self) -> None:
        self.assertEqual(compute_schedule(policy(jitter_ratio=0.3)), compute_schedule(policy(jitter_ratio=0.3)))

    def test_integer_inputs_accepted(self) -> None:
        schedule = compute_schedule(RetryPolicy(base_delay_s=1, multiplier=2, max_delay_s=4, max_retries=3))
        self.assertEqual([d.nominal_s for d in schedule.delays], [1.0, 2.0, 4.0])

    def test_result_types_and_immutability(self) -> None:
        schedule = compute_schedule(policy(max_retries=2))
        self.assertIsInstance(schedule, RetrySchedule)
        self.assertIsInstance(schedule.delays, tuple)
        self.assertIsInstance(schedule.delays[0], RetryDelay)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.delays[0].nominal_s = 99.0  # type: ignore[misc]


class TestPolicyValidation(unittest.TestCase):
    def test_rejects_non_policy(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedule({"base_delay_s": 1})  # type: ignore[arg-type]

    def test_rejects_bad_numbers(self) -> None:
        cases = [
            ({"base_delay_s": 0}, ValueError),
            ({"base_delay_s": -1.0}, ValueError),
            ({"base_delay_s": float("nan")}, ValueError),
            ({"base_delay_s": float("inf")}, ValueError),
            ({"base_delay_s": "1"}, TypeError),
            ({"base_delay_s": True}, TypeError),
            ({"multiplier": 0.5}, ValueError),
            ({"multiplier": float("nan")}, ValueError),
            ({"multiplier": None}, TypeError),
            ({"max_delay_s": 0}, ValueError),
            ({"max_delay_s": 0.5}, ValueError),
            ({"max_delay_s": float("-inf")}, ValueError),
            ({"max_retries": -1}, ValueError),
            ({"max_retries": 1.0}, TypeError),
            ({"max_retries": False}, TypeError),
            ({"jitter_ratio": -0.1}, ValueError),
            ({"jitter_ratio": 1.0}, ValueError),
            ({"jitter_ratio": float("nan")}, ValueError),
            ({"jitter_ratio": "0.1"}, TypeError),
        ]
        for overrides, error in cases:
            with self.subTest(overrides=overrides), self.assertRaises(error):
                compute_schedule(policy(**overrides))

    def test_error_messages_name_the_field(self) -> None:
        with self.assertRaisesRegex(ValueError, "jitter_ratio"):
            compute_schedule(policy(jitter_ratio=1.5))
        with self.assertRaisesRegex(TypeError, "max_retries"):
            compute_schedule(policy(max_retries="3"))

    def test_base_cannot_exceed_cap(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            compute_schedule(policy(base_delay_s=20.0, max_delay_s=10.0))


class TestCheckBudget(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = compute_schedule(policy(jitter_ratio=0.25, max_retries=3))
        # nominal 1+2+4 = 7, worst case 1.25+2.5+5 = 8.75

    def test_fits_both(self) -> None:
        result = check_budget(self.schedule, 10)
        self.assertEqual(result, BudgetCheck(10.0, 7.0, 8.75, True, True))

    def test_fits_nominal_only(self) -> None:
        result = check_budget(self.schedule, 8)
        self.assertTrue(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_fits_neither(self) -> None:
        result = check_budget(self.schedule, 6.99)
        self.assertFalse(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_exact_boundary_fits(self) -> None:
        result = check_budget(self.schedule, 8.75)
        self.assertTrue(result.fits_worst_case)
        self.assertTrue(result.fits_nominal)

    def test_zero_budget_with_empty_schedule(self) -> None:
        empty = compute_schedule(policy(max_retries=0))
        result = check_budget(empty, 0)
        self.assertTrue(result.fits_nominal)
        self.assertTrue(result.fits_worst_case)

    def test_zero_budget_with_retries(self) -> None:
        result = check_budget(self.schedule, 0)
        self.assertFalse(result.fits_nominal)
        self.assertFalse(result.fits_worst_case)

    def test_worst_case_implies_nominal(self) -> None:
        for budget in (0, 1, 7, 8, 8.75, 9, 100):
            with self.subTest(budget=budget):
                result = check_budget(self.schedule, budget)
                self.assertTrue(not result.fits_worst_case or result.fits_nominal)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(TypeError):
            check_budget({"delays": ()}, 10)  # type: ignore[arg-type]
        for budget, error in [(-1, ValueError), (float("nan"), ValueError), (float("inf"), ValueError),
                              ("10", TypeError), (True, TypeError), (None, TypeError)]:
            with self.subTest(budget=budget), self.assertRaises(error):
                check_budget(self.schedule, budget)


if __name__ == "__main__":
    unittest.main()
