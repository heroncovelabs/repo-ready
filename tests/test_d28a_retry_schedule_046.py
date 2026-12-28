import unittest

from repo_ready.d28a_retry_schedule_046 import (
    MAX_ATTEMPTS,
    BudgetCheck,
    RetryPolicy,
    RetryScheduleError,
    Schedule,
    ScheduledAttempt,
    build_schedule,
    check_budget,
    jittered_delay,
    policy_from_mapping,
    truncate_to_budget,
)


def make_policy(**overrides: object) -> RetryPolicy:
    values: dict[str, object] = {
        "base_delay": 1.0,
        "multiplier": 2.0,
        "max_delay": 10.0,
        "max_attempts": 5,
        "jitter": 0.0,
        "total_budget": None,
    }
    values.update(overrides)
    return RetryPolicy(**values)  # type: ignore[arg-type]


class TestHappyPath(unittest.TestCase):
    def test_exponential_growth_without_jitter(self) -> None:
        schedule = build_schedule(make_policy())
        self.assertEqual([a.nominal for a in schedule.attempts], [1.0, 2.0, 4.0, 8.0])
        self.assertEqual([a.index for a in schedule.attempts], [1, 2, 3, 4])

    def test_zero_jitter_gives_degenerate_bands(self) -> None:
        for attempt in build_schedule(make_policy()).attempts:
            self.assertEqual(attempt.low, attempt.nominal)
            self.assertEqual(attempt.high, attempt.nominal)

    def test_cap_applies_to_nominal_delay(self) -> None:
        schedule = build_schedule(make_policy(max_attempts=7))
        self.assertEqual(
            [a.nominal for a in schedule.attempts], [1.0, 2.0, 4.0, 8.0, 10.0, 10.0]
        )

    def test_jitter_band_is_symmetric_and_clamped(self) -> None:
        schedule = build_schedule(make_policy(jitter=0.5))
        self.assertEqual([a.low for a in schedule.attempts], [0.5, 1.0, 2.0, 4.0])
        # high of the last retry (8 * 1.5 = 12) is clamped to max_delay 10
        self.assertEqual([a.high for a in schedule.attempts], [1.5, 3.0, 6.0, 10.0])

    def test_cumulative_start_and_worst_end(self) -> None:
        schedule = build_schedule(make_policy(jitter=0.5))
        self.assertEqual([a.start for a in schedule.attempts], [0.0, 1.0, 3.0, 7.0])
        self.assertEqual([a.worst_end for a in schedule.attempts], [1.5, 4.5, 10.5, 20.5])
        self.assertEqual(schedule.nominal_total, 15.0)
        self.assertEqual(schedule.worst_case_total, 20.5)
        self.assertEqual(schedule.retries, 4)

    def test_build_is_deterministic(self) -> None:
        p = make_policy(jitter=0.25, max_attempts=9)
        self.assertEqual(build_schedule(p), build_schedule(p))

    def test_jittered_delay_endpoints_and_midpoint(self) -> None:
        attempt = build_schedule(make_policy(jitter=0.5)).attempts[1]
        self.assertEqual(jittered_delay(attempt, 0.0), 1.0)
        self.assertEqual(jittered_delay(attempt, 1.0), 3.0)
        self.assertEqual(jittered_delay(attempt, 0.5), 2.0)

    def test_truncate_keeps_prefix_that_fits(self) -> None:
        schedule = build_schedule(make_policy(jitter=0.5))
        kept = truncate_to_budget(schedule, 10.5)
        self.assertEqual([a.index for a in kept.attempts], [1, 2, 3])

    def test_check_budget_fits_exactly_at_boundary(self) -> None:
        schedule = build_schedule(make_policy(jitter=0.5))
        result = check_budget(schedule, 20.5)
        self.assertEqual(result, BudgetCheck(20.5, 20.5, True, 4))

    def test_check_budget_reports_retries_within_budget(self) -> None:
        schedule = build_schedule(make_policy(jitter=0.5))
        result = check_budget(schedule, 5.0)
        self.assertFalse(result.fits)
        self.assertEqual(result.retries_within_budget, 2)
        self.assertEqual(result.worst_case_total, 20.5)

    def test_policy_from_mapping_round_trip(self) -> None:
        p = policy_from_mapping(
            {"base_delay": 0.5, "multiplier": 3, "max_delay": 4, "max_attempts": 3}
        )
        self.assertEqual(p, RetryPolicy(0.5, 3.0, 4.0, 3, 0.0, None))
        self.assertEqual(p.multiplier, 3)
        self.assertEqual(p.jitter, 0.0)
        self.assertIsNone(p.total_budget)


class TestBoundaries(unittest.TestCase):
    def test_single_attempt_has_no_retries(self) -> None:
        schedule = build_schedule(make_policy(max_attempts=1))
        self.assertEqual(schedule.attempts, ())
        self.assertEqual(schedule.retries, 0)
        self.assertEqual(schedule.worst_case_total, 0.0)
        self.assertEqual(schedule.nominal_total, 0.0)

    def test_max_attempts_upper_bound_accepted(self) -> None:
        schedule = build_schedule(make_policy(max_attempts=MAX_ATTEMPTS))
        self.assertEqual(schedule.retries, MAX_ATTEMPTS - 1)

    def test_max_attempts_above_bound_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts"):
            make_policy(max_attempts=MAX_ATTEMPTS + 1)

    def test_multiplier_one_is_constant(self) -> None:
        schedule = build_schedule(make_policy(multiplier=1.0, max_attempts=4))
        self.assertEqual([a.nominal for a in schedule.attempts], [1.0, 1.0, 1.0])

    def test_base_equal_to_max_is_allowed(self) -> None:
        schedule = build_schedule(make_policy(base_delay=5.0, max_delay=5.0, max_attempts=3))
        self.assertEqual([a.nominal for a in schedule.attempts], [5.0, 5.0])

    def test_jitter_zero_accepted_and_just_below_one_accepted(self) -> None:
        make_policy(jitter=0.0)
        make_policy(jitter=0.999)

    def test_jitter_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter"):
            make_policy(jitter=1.0)

    def test_jitter_negative_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "jitter"):
            make_policy(jitter=-0.1)

    def test_fraction_bounds_inclusive(self) -> None:
        attempt = build_schedule(make_policy(jitter=0.5)).attempts[0]
        self.assertEqual(jittered_delay(attempt, 0), 0.5)
        self.assertEqual(jittered_delay(attempt, 1), 1.5)

    def test_fraction_out_of_range_rejected(self) -> None:
        attempt = build_schedule(make_policy(jitter=0.5)).attempts[0]
        with self.assertRaisesRegex(RetryScheduleError, "fraction"):
            jittered_delay(attempt, 1.01)
        with self.assertRaisesRegex(RetryScheduleError, "fraction"):
            jittered_delay(attempt, -0.01)

    def test_budget_smaller_than_first_delay_truncates_to_empty(self) -> None:
        schedule = build_schedule(make_policy())
        self.assertEqual(truncate_to_budget(schedule, 0.5).attempts, ())

    def test_budget_larger_than_total_keeps_everything(self) -> None:
        schedule = build_schedule(make_policy())
        self.assertEqual(truncate_to_budget(schedule, 1000.0), schedule)

    def test_empty_schedule_budget_check(self) -> None:
        result = check_budget(build_schedule(make_policy(max_attempts=1)), 1.0)
        self.assertEqual(result, BudgetCheck(1.0, 0.0, True, 0))

    def test_total_budget_positive_only(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "total_budget"):
            make_policy(total_budget=0)
        self.assertEqual(make_policy(total_budget=0.1).total_budget, 0.1)


class TestOrdering(unittest.TestCase):
    def test_indices_are_strictly_ascending(self) -> None:
        indices = [a.index for a in build_schedule(make_policy(max_attempts=20)).attempts]
        self.assertEqual(indices, list(range(1, 20)))

    def test_starts_and_worst_ends_are_non_decreasing(self) -> None:
        attempts = build_schedule(make_policy(jitter=0.3, max_attempts=12)).attempts
        starts = [a.start for a in attempts]
        ends = [a.worst_end for a in attempts]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(ends, sorted(ends))

    def test_truncation_preserves_order_and_prefix(self) -> None:
        full = build_schedule(make_policy(max_attempts=10))
        kept = truncate_to_budget(full, 12.0)
        self.assertEqual(kept.attempts, full.attempts[: len(kept.attempts)])


class TestMalformedRecords(unittest.TestCase):
    VALID = {"base_delay": 1, "multiplier": 2, "max_delay": 8, "max_attempts": 3}

    def test_missing_required_fields_listed_sorted(self) -> None:
        with self.assertRaisesRegex(
            RetryScheduleError, r"missing required field\(s\): base_delay, max_attempts"
        ):
            policy_from_mapping({"multiplier": 2, "max_delay": 8})

    def test_unknown_fields_listed_sorted(self) -> None:
        record = dict(self.VALID, zeta=1, alpha=2)
        with self.assertRaisesRegex(
            RetryScheduleError, r"unknown field\(s\): alpha, zeta"
        ):
            policy_from_mapping(record)

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "mapping"):
            policy_from_mapping([("base_delay", 1)])  # type: ignore[arg-type]

    def test_string_number_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay"):
            policy_from_mapping(dict(self.VALID, base_delay="1"))

    def test_bool_is_not_a_number(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts"):
            policy_from_mapping(dict(self.VALID, max_attempts=True))

    def test_float_attempts_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts must be an int"):
            policy_from_mapping(dict(self.VALID, max_attempts=3.0))

    def test_none_value_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier"):
            policy_from_mapping(dict(self.VALID, multiplier=None))

    def test_nan_and_inf_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RetryScheduleError, "finite"):
                    policy_from_mapping(dict(self.VALID, max_delay=bad))

    def test_valid_record_round_trip(self) -> None:
        p = policy_from_mapping(dict(self.VALID, jitter=0.2, total_budget=30))
        self.assertEqual(p, make_policy(base_delay=1.0, multiplier=2.0, max_delay=8.0,
                                        max_attempts=3, jitter=0.2, total_budget=30.0))


class TestInvalidInputs(unittest.TestCase):
    def test_base_delay_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay must be > 0"):
            make_policy(base_delay=0)

    def test_base_delay_negative_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "base_delay"):
            make_policy(base_delay=-1.0)

    def test_max_delay_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_delay must be > 0"):
            make_policy(max_delay=0)

    def test_max_below_base_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be >= base_delay"):
            make_policy(base_delay=5.0, max_delay=4.0)

    def test_multiplier_below_one_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "multiplier must be >= 1.0"):
            make_policy(multiplier=0.99)

    def test_max_attempts_zero_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "max_attempts"):
            make_policy(max_attempts=0)

    def test_negative_budget_rejected(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "total_budget"):
            make_policy(total_budget=-5)

    def test_check_budget_rejects_zero_budget(self) -> None:
        schedule = build_schedule(make_policy())
        with self.assertRaisesRegex(RetryScheduleError, "budget must be > 0"):
            check_budget(schedule, 0)

    def test_truncate_rejects_nan_budget(self) -> None:
        schedule = build_schedule(make_policy())
        with self.assertRaisesRegex(RetryScheduleError, "finite"):
            truncate_to_budget(schedule, float("nan"))

    def test_build_rejects_non_policy(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be a RetryPolicy"):
            build_schedule({"base_delay": 1})  # type: ignore[arg-type]

    def test_check_budget_rejects_non_schedule(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "must be a Schedule"):
            check_budget("nope", 1.0)  # type: ignore[arg-type]

    def test_jittered_delay_rejects_non_attempt(self) -> None:
        with self.assertRaisesRegex(RetryScheduleError, "ScheduledAttempt"):
            jittered_delay({"low": 1}, 0.5)  # type: ignore[arg-type]

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            make_policy(base_delay=0)

    def test_policy_is_immutable(self) -> None:
        p = make_policy()
        with self.assertRaises(AttributeError):
            p.base_delay = 3.0  # type: ignore[misc]

    def test_scheduled_attempt_is_immutable(self) -> None:
        a = build_schedule(make_policy()).attempts[0]
        self.assertIsInstance(a, ScheduledAttempt)
        with self.assertRaises(AttributeError):
            a.low = 0.0  # type: ignore[misc]

    def test_schedule_type(self) -> None:
        self.assertIsInstance(build_schedule(make_policy()), Schedule)


if __name__ == "__main__":
    unittest.main()
