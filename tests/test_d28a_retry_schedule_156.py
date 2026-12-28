import dataclasses
import unittest

from repo_ready.d28a_retry_schedule_156 import (
    RetryPolicy,
    RetryScheduleError,
    ScheduledRetry,
    build_schedule,
    jitter_bounds,
    jitter_delay,
    nominal_delay,
    within_budget,
)


def policy(**overrides) -> RetryPolicy:
    values = dict(max_retries=5, base_delay_s=1.0, multiplier=2.0, max_delay_s=100.0)
    values.update(overrides)
    return RetryPolicy(**values)


class TestRetryPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        p = RetryPolicy(max_retries=3, base_delay_s=0.5)
        self.assertEqual(p.multiplier, 2.0)
        self.assertEqual(p.max_delay_s, 60.0)
        self.assertEqual(p.jitter_ratio, 0.0)
        self.assertIsNone(p.budget_s)

    def test_is_frozen(self) -> None:
        p = policy()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.max_retries = 9  # type: ignore[misc]

    def test_zero_retries_is_allowed(self) -> None:
        self.assertEqual(policy(max_retries=0).max_retries, 0)

    def test_boundary_values_are_allowed(self) -> None:
        p = policy(base_delay_s=0.0, multiplier=1.0, max_delay_s=0.0, jitter_ratio=1.0, budget_s=0.0)
        self.assertEqual(p.jitter_ratio, 1.0)
        self.assertEqual(p.budget_s, 0.0)

    def test_int_delays_are_accepted(self) -> None:
        self.assertEqual(policy(base_delay_s=2, max_delay_s=10).base_delay_s, 2)

    def test_rejects_negative_retries(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be >= 0"):
            policy(max_retries=-1)

    def test_rejects_non_int_retries(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be an int"):
            policy(max_retries=2.0)

    def test_rejects_bool_retries(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_retries must be an int"):
            policy(max_retries=True)

    def test_rejects_negative_base(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be >= 0"):
            policy(base_delay_s=-0.1)

    def test_rejects_nan_base(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must be finite"):
            policy(base_delay_s=float("nan"))

    def test_rejects_infinite_max_delay(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_delay_s must be finite"):
            policy(max_delay_s=float("inf"))

    def test_rejects_string_multiplier(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be a real number, got str"):
            policy(multiplier="2")

    def test_rejects_bool_multiplier(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be a real number"):
            policy(multiplier=True)

    def test_rejects_multiplier_below_one(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1"):
            policy(multiplier=0.99)

    def test_rejects_jitter_above_one(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be <= 1"):
            policy(jitter_ratio=1.01)

    def test_rejects_negative_jitter(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter_ratio must be >= 0"):
            policy(jitter_ratio=-0.01)

    def test_rejects_base_above_cap(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay_s must not exceed max_delay_s"):
            policy(base_delay_s=200.0, max_delay_s=100.0)

    def test_rejects_negative_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            policy(budget_s=-1.0)

    def test_rejects_nan_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be finite"):
            policy(budget_s=float("nan"))

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(RetryScheduleError, ValueError))


class TestNominalDelay(unittest.TestCase):
    def test_exponential_growth(self) -> None:
        p = policy()
        self.assertEqual([nominal_delay(p, k) for k in range(1, 6)], [1.0, 2.0, 4.0, 8.0, 16.0])

    def test_cap_is_applied(self) -> None:
        p = policy(max_delay_s=5.0)
        self.assertEqual([nominal_delay(p, k) for k in range(1, 6)], [1.0, 2.0, 4.0, 5.0, 5.0])

    def test_multiplier_one_is_constant(self) -> None:
        p = policy(multiplier=1.0)
        self.assertEqual({nominal_delay(p, k) for k in range(1, 10)}, {1.0})

    def test_zero_base_is_zero(self) -> None:
        p = policy(base_delay_s=0.0)
        self.assertEqual(nominal_delay(p, 7), 0.0)

    def test_huge_retry_number_does_not_overflow(self) -> None:
        p = policy(multiplier=10.0, max_delay_s=50.0)
        self.assertEqual(nominal_delay(p, 10_000), 50.0)

    def test_returns_float(self) -> None:
        self.assertIsInstance(nominal_delay(policy(base_delay_s=1), 1), float)

    def test_rejects_zero_retry(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "retry must be >= 1"):
            nominal_delay(policy(), 0)

    def test_rejects_bool_retry(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "retry must be an int"):
            nominal_delay(policy(), True)

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy, got dict"):
            nominal_delay({"base_delay_s": 1}, 1)  # type: ignore[arg-type]


class TestJitterBounds(unittest.TestCase):
    def test_zero_jitter_collapses_to_nominal(self) -> None:
        self.assertEqual(jitter_bounds(policy(), 3), (4.0, 4.0))

    def test_symmetric_band(self) -> None:
        self.assertEqual(jitter_bounds(policy(jitter_ratio=0.5), 3), (2.0, 6.0))

    def test_full_jitter_lower_bound_is_zero(self) -> None:
        self.assertEqual(jitter_bounds(policy(jitter_ratio=1.0), 2), (0.0, 4.0))

    def test_high_bound_is_capped(self) -> None:
        p = policy(max_delay_s=5.0, jitter_ratio=0.5)
        self.assertEqual(jitter_bounds(p, 4), (2.5, 5.0))

    def test_bounds_are_floats(self) -> None:
        low, high = jitter_bounds(policy(jitter_ratio=0.25), 1)
        self.assertIsInstance(low, float)
        self.assertIsInstance(high, float)


class TestJitterDelay(unittest.TestCase):
    def test_fraction_zero_is_low_bound(self) -> None:
        self.assertEqual(jitter_delay(policy(jitter_ratio=0.5), 3, 0.0), 2.0)

    def test_fraction_one_is_high_bound(self) -> None:
        self.assertEqual(jitter_delay(policy(jitter_ratio=0.5), 3, 1.0), 6.0)

    def test_fraction_half_is_midpoint(self) -> None:
        self.assertEqual(jitter_delay(policy(jitter_ratio=0.5), 3, 0.5), 4.0)

    def test_rejects_fraction_out_of_range(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"fraction must be <= 1"):
            jitter_delay(policy(), 1, 1.5)
        with self.assertRaisesRegex(RetryScheduleError, r"fraction must be >= 0"):
            jitter_delay(policy(), 1, -0.1)

    def test_rejects_non_numeric_fraction(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "fraction must be a real number"):
            jitter_delay(policy(), 1, "0.5")  # type: ignore[arg-type]


class TestBuildSchedule(unittest.TestCase):
    def test_no_jitter_schedule(self) -> None:
        s = build_schedule(policy(), jitter_fractions=[0.0] * 5)
        self.assertEqual([r.delay_s for r in s.retries], [1.0, 2.0, 4.0, 8.0, 16.0])
        self.assertEqual(s.total_s, 31.0)
        self.assertFalse(s.truncated)

    def test_retry_numbers_are_ascending_and_contiguous(self) -> None:
        s = build_schedule(policy(), jitter_fractions=[0.3] * 5)
        self.assertEqual([r.retry for r in s.retries], [1, 2, 3, 4, 5])

    def test_cumulative_matches_running_sum(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.2), jitter_fractions=[0.0, 0.5, 1.0, 0.25, 0.75])
        running = 0.0
        for r in s.retries:
            running += r.delay_s
            self.assertAlmostEqual(r.cumulative_s, running)
        self.assertAlmostEqual(s.total_s, running)

    def test_entries_carry_bounds(self) -> None:
        s = build_schedule(policy(jitter_ratio=0.5), jitter_fractions=[0.5] * 5)
        first = s.retries[0]
        self.assertIsInstance(first, ScheduledRetry)
        self.assertEqual((first.nominal_s, first.low_s, first.high_s), (1.0, 0.5, 1.5))

    def test_every_delay_within_its_jitter_bounds(self) -> None:
        p = policy(jitter_ratio=0.3, max_delay_s=10.0)
        s = build_schedule(p, seed=7)
        for r in s.retries:
            self.assertGreaterEqual(r.delay_s, r.low_s)
            self.assertLessEqual(r.delay_s, r.high_s)
            self.assertLessEqual(r.delay_s, p.max_delay_s)

    def test_seeded_output_is_deterministic(self) -> None:
        p = policy(jitter_ratio=0.4)
        self.assertEqual(build_schedule(p, seed=42), build_schedule(p, seed=42))

    def test_different_seeds_differ(self) -> None:
        p = policy(jitter_ratio=0.4)
        self.assertNotEqual(build_schedule(p, seed=1), build_schedule(p, seed=2))

    def test_default_seed_is_zero(self) -> None:
        p = policy(jitter_ratio=0.4)
        self.assertEqual(build_schedule(p), build_schedule(p, seed=0))

    def test_explicit_fractions_ignore_seed(self) -> None:
        p = policy(jitter_ratio=0.4)
        fr = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.assertEqual(build_schedule(p, jitter_fractions=fr, seed=1),
                         build_schedule(p, jitter_fractions=fr, seed=99))

    def test_extra_fractions_are_ignored(self) -> None:
        p = policy(max_retries=2)
        self.assertEqual(build_schedule(p, jitter_fractions=[0.0, 0.0, 0.9, 0.9]),
                         build_schedule(p, jitter_fractions=[0.0, 0.0]))

    def test_zero_retries_gives_empty_schedule(self) -> None:
        s = build_schedule(policy(max_retries=0))
        self.assertEqual(s.retries, ())
        self.assertEqual(s.total_s, 0.0)
        self.assertFalse(s.truncated)

    def test_empty_fractions_with_zero_retries(self) -> None:
        s = build_schedule(policy(max_retries=0), jitter_fractions=[])
        self.assertEqual(s.retries, ())

    def test_accepts_generator_fractions(self) -> None:
        s = build_schedule(policy(max_retries=2), jitter_fractions=(f for f in [0.0, 1.0]))
        self.assertEqual(len(s.retries), 2)

    def test_schedule_is_tuple(self) -> None:
        self.assertIsInstance(build_schedule(policy(max_retries=1), jitter_fractions=[0]).retries, tuple)

    def test_short_fractions_raise(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "at least 5 values, got 4"):
            build_schedule(policy(), jitter_fractions=[0.0] * 4)

    def test_malformed_fraction_record_raises_with_index(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"jitter_fractions\[2\] must be a real number"):
            build_schedule(policy(), jitter_fractions=[0.0, 0.0, None, 0.0, 0.0])  # type: ignore[list-item]

    def test_out_of_range_fraction_raises_with_index(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"jitter_fractions\[1\] must be <= 1"):
            build_schedule(policy(), jitter_fractions=[0.0, 2.0, 0.0, 0.0, 0.0])

    def test_nan_fraction_raises(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, r"jitter_fractions\[0\] must be finite"):
            build_schedule(policy(), jitter_fractions=[float("nan")] * 5)

    def test_bool_fraction_raises(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be a real number"):
            build_schedule(policy(), jitter_fractions=[True] * 5)

    def test_non_iterable_fractions_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_schedule(policy(), jitter_fractions=1.0)  # type: ignore[arg-type]

    def test_rejects_bool_seed(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "seed must be an int"):
            build_schedule(policy(), seed=True)

    def test_rejects_float_seed(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "seed must be an int"):
            build_schedule(policy(), seed=1.5)  # type: ignore[arg-type]

    def test_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "policy must be a RetryPolicy"):
            build_schedule(None)  # type: ignore[arg-type]


class TestBudget(unittest.TestCase):
    def test_no_budget_is_never_truncated(self) -> None:
        s = build_schedule(policy(max_retries=5, max_delay_s=100.0), jitter_fractions=[0.0] * 5)
        self.assertFalse(s.truncated)
        self.assertEqual(len(s.retries), 5)

    def test_budget_exactly_met_is_not_truncated(self) -> None:
        s = build_schedule(policy(budget_s=31.0), jitter_fractions=[0.0] * 5)
        self.assertFalse(s.truncated)
        self.assertEqual(len(s.retries), 5)
        self.assertEqual(s.total_s, 31.0)

    def test_budget_one_under_truncates_last(self) -> None:
        s = build_schedule(policy(budget_s=30.999), jitter_fractions=[0.0] * 5)
        self.assertTrue(s.truncated)
        self.assertEqual([r.retry for r in s.retries], [1, 2, 3, 4])
        self.assertEqual(s.total_s, 15.0)

    def test_budget_zero_yields_no_retries(self) -> None:
        s = build_schedule(policy(budget_s=0.0), jitter_fractions=[0.0] * 5)
        self.assertTrue(s.truncated)
        self.assertEqual(s.retries, ())

    def test_zero_delay_retries_fit_zero_budget(self) -> None:
        s = build_schedule(policy(base_delay_s=0.0, budget_s=0.0, max_retries=3))
        self.assertFalse(s.truncated)
        self.assertEqual(len(s.retries), 3)

    def test_budget_uses_jittered_delays(self) -> None:
        # With full-high jitter the first delay is 2.0, so a budget of 1.9 stops at once.
        s = build_schedule(policy(jitter_ratio=1.0, budget_s=1.9), jitter_fractions=[1.0] * 5)
        self.assertTrue(s.truncated)
        self.assertEqual(s.retries, ())

    def test_truncated_schedule_total_within_budget(self) -> None:
        s = build_schedule(policy(budget_s=10.0), jitter_fractions=[0.0] * 5)
        self.assertLessEqual(s.total_s, 10.0)
        self.assertTrue(within_budget(s.retries, 10.0))


class TestWithinBudget(unittest.TestCase):
    def _items(self, *delays):
        out = []
        total = 0.0
        for i, d in enumerate(delays, start=1):
            total += d
            out.append(ScheduledRetry(i, d, d, d, d, total))
        return out

    def test_empty_schedule_fits_any_budget(self) -> None:
        self.assertTrue(within_budget([], 0.0))

    def test_none_budget_is_unbounded(self) -> None:
        self.assertTrue(within_budget(self._items(1e9), None))

    def test_sum_equal_to_budget_fits(self) -> None:
        self.assertTrue(within_budget(self._items(1.5, 2.5), 4.0))

    def test_sum_above_budget_does_not_fit(self) -> None:
        self.assertFalse(within_budget(self._items(1.5, 2.5), 3.9))

    def test_rejects_negative_budget(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "budget_s must be >= 0"):
            within_budget([], -1.0)

    def test_rejects_non_retry_item(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "schedule items must be ScheduledRetry, got float"):
            within_budget([1.0], 5.0)  # type: ignore[list-item]


class TestDeterminismAndOrdering(unittest.TestCase):
    def test_repeated_builds_are_identical(self) -> None:
        p = policy(jitter_ratio=0.25, budget_s=50.0, max_retries=8)
        self.assertEqual(build_schedule(p, seed=3), build_schedule(p, seed=3))

    def test_output_order_is_by_retry_number(self) -> None:
        s = build_schedule(policy(max_retries=6, jitter_ratio=0.5), seed=11)
        numbers = [r.retry for r in s.retries]
        self.assertEqual(numbers, sorted(numbers))

    def test_cumulative_is_non_decreasing(self) -> None:
        s = build_schedule(policy(max_retries=6, jitter_ratio=0.5), seed=11)
        totals = [r.cumulative_s for r in s.retries]
        self.assertEqual(totals, sorted(totals))


if __name__ == "__main__":
    unittest.main()
