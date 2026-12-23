import unittest

from repo_ready.calendar_business_day_stepper_a23p1 import (
    BusinessDayError,
    add_business_days,
    is_business_day,
    normalize_holidays,
    parse_iso_date,
    step_business_days,
    subtract_business_days,
)

# 2024-01-01 was a Monday, so the weeks below are easy to reason about:
#   Fri 01-05 | Sat 01-06 | Sun 01-07 | Mon 01-08 | Tue 01-09 | Wed 01-10
#   Thu 01-11 | Fri 01-12 | Sat 01-13 | Sun 01-14 | Mon 01-15 | ...


class TestParseIsoDate(unittest.TestCase):
    def test_parses_valid_date(self) -> None:
        self.assertEqual(parse_iso_date("2024-02-29").isoformat(), "2024-02-29")

    def test_rejects_non_string(self) -> None:
        for value in (None, 20240105, 2024):
            with self.subTest(value=value), self.assertRaises(BusinessDayError):
                parse_iso_date(value)  # type: ignore[arg-type]

    def test_rejects_wrong_shape(self) -> None:
        for value in ("", "2024-1-5", "2024/01/05", "05-01-2024", " 2024-01-05", "2024-01-05T00:00", "2024-01-05\n"):
            with self.subTest(value=value), self.assertRaises(BusinessDayError):
                parse_iso_date(value)

    def test_rejects_impossible_calendar_dates(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-00-10", "2024-04-31"):
            with self.subTest(value=value), self.assertRaises(BusinessDayError):
                parse_iso_date(value)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_iso_date("nope")


class TestNormalizeHolidays(unittest.TestCase):
    def test_none_means_no_holidays(self) -> None:
        self.assertEqual(normalize_holidays(None), frozenset())

    def test_empty_iterable(self) -> None:
        self.assertEqual(normalize_holidays([]), frozenset())

    def test_duplicates_collapse(self) -> None:
        self.assertEqual(len(normalize_holidays(["2024-01-01", "2024-01-01"])), 1)

    def test_accepts_any_iterable(self) -> None:
        result = normalize_holidays(iter(["2024-01-08"]))
        self.assertEqual(len(result), 1)

    def test_bare_string_is_rejected(self) -> None:
        with self.assertRaises(BusinessDayError):
            normalize_holidays("2024-01-01")  # type: ignore[arg-type]

    def test_invalid_entry_is_rejected(self) -> None:
        with self.assertRaises(BusinessDayError):
            normalize_holidays(["2024-01-01", "not-a-date"])


class TestIsBusinessDay(unittest.TestCase):
    def test_weekdays_are_business_days(self) -> None:
        for day in ("2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"):
            with self.subTest(day=day):
                self.assertTrue(is_business_day(day))

    def test_weekends_are_not_business_days(self) -> None:
        for day in ("2024-01-06", "2024-01-07", "2024-01-13", "2024-01-14"):
            with self.subTest(day=day):
                self.assertFalse(is_business_day(day))

    def test_holiday_on_weekday_is_not_business_day(self) -> None:
        self.assertFalse(is_business_day("2024-01-08", ["2024-01-08"]))

    def test_holiday_on_weekend_changes_nothing(self) -> None:
        self.assertFalse(is_business_day("2024-01-06", ["2024-01-08"]))

    def test_invalid_day_raises(self) -> None:
        with self.assertRaises(BusinessDayError):
            is_business_day("2024-02-30")


class TestAddBusinessDays(unittest.TestCase):
    def test_zero_returns_start_even_on_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-06", 0), "2024-01-06")

    def test_zero_returns_start_on_business_day(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 0), "2024-01-08")

    def test_one_day_from_weekday(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1), "2024-01-09")

    def test_friday_plus_one_skips_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1), "2024-01-08")

    def test_saturday_plus_one_lands_on_monday(self) -> None:
        self.assertEqual(add_business_days("2024-01-06", 1), "2024-01-08")

    def test_sunday_plus_one_lands_on_monday(self) -> None:
        self.assertEqual(add_business_days("2024-01-07", 1), "2024-01-08")

    def test_full_week_span(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 5), "2024-01-12")

    def test_crosses_weekend_boundary_multiple_weeks(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 10), "2024-01-19")

    def test_start_day_is_not_counted(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 4), "2024-01-12")

    def test_holiday_is_skipped(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1, ["2024-01-09"]), "2024-01-10")

    def test_holiday_on_friday_extends_over_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-11", 1, ["2024-01-12"]), "2024-01-15")

    def test_consecutive_holidays_are_all_skipped(self) -> None:
        holidays = ["2024-01-09", "2024-01-10", "2024-01-11"]
        self.assertEqual(add_business_days("2024-01-08", 1, holidays), "2024-01-12")

    def test_holiday_on_weekend_is_ignored(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1, ["2024-01-06"]), "2024-01-08")

    def test_holiday_outside_path_is_ignored(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1, ["2030-07-04"]), "2024-01-09")

    def test_duplicate_holidays_do_not_double_skip(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1, ["2024-01-09", "2024-01-09"]), "2024-01-10")

    def test_holiday_on_start_day_is_not_counted_again(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1, ["2024-01-08"]), "2024-01-09")

    def test_leap_day_is_handled(self) -> None:
        # 2024-02-29 is a Thursday.
        self.assertEqual(add_business_days("2024-02-28", 1), "2024-02-29")
        self.assertEqual(add_business_days("2024-02-29", 1), "2024-03-01")

    def test_year_boundary(self) -> None:
        # 2023-12-29 is a Friday.
        self.assertEqual(add_business_days("2023-12-29", 1), "2024-01-01")

    def test_large_count_is_deterministic(self) -> None:
        first = add_business_days("2024-01-01", 1000, ["2024-06-03"])
        second = add_business_days("2024-01-01", 1000, ["2024-06-03"])
        self.assertEqual(first, second)

    def test_accepts_tuple_and_set_holidays(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", 1, ("2024-01-09",)), "2024-01-10")
        self.assertEqual(add_business_days("2024-01-08", 1, {"2024-01-09"}), "2024-01-10")

    def test_rejects_negative_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            add_business_days("2024-01-08", -1)

    def test_rejects_non_integer_days(self) -> None:
        for value in (1.0, "1", None):
            with self.subTest(value=value), self.assertRaises(BusinessDayError):
                add_business_days("2024-01-08", value)  # type: ignore[arg-type]

    def test_rejects_bool_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            add_business_days("2024-01-08", True)  # type: ignore[arg-type]

    def test_rejects_invalid_start(self) -> None:
        with self.assertRaises(BusinessDayError):
            add_business_days("2024-02-30", 1)

    def test_rejects_invalid_holiday(self) -> None:
        with self.assertRaises(BusinessDayError):
            add_business_days("2024-01-08", 1, ["2024-99-01"])


class TestSubtractBusinessDays(unittest.TestCase):
    def test_zero_returns_start(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-06", 0), "2024-01-06")

    def test_one_day_back_from_monday_lands_on_friday(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-08", 1), "2024-01-05")

    def test_one_day_back_from_saturday_lands_on_friday(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-06", 1), "2024-01-05")

    def test_one_day_back_from_sunday_lands_on_friday(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-07", 1), "2024-01-05")

    def test_full_week_back(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-12", 5), "2024-01-05")

    def test_crosses_multiple_weeks(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-19", 10), "2024-01-05")

    def test_holiday_is_skipped_backwards(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-10", 1, ["2024-01-09"]), "2024-01-08")

    def test_holiday_on_friday_extends_over_weekend_backwards(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-08", 1, ["2024-01-05"]), "2024-01-04")

    def test_year_boundary_backwards(self) -> None:
        # 2024-01-01 is a Monday; the previous business day is Friday 2023-12-29.
        self.assertEqual(subtract_business_days("2024-01-01", 1), "2023-12-29")

    def test_rejects_negative_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            subtract_business_days("2024-01-08", -2)

    def test_rejects_bool_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            subtract_business_days("2024-01-08", False)  # type: ignore[arg-type]

    def test_rejects_invalid_start(self) -> None:
        with self.assertRaises(BusinessDayError):
            subtract_business_days("01/08/2024", 1)


class TestStepBusinessDays(unittest.TestCase):
    def test_positive_matches_add(self) -> None:
        self.assertEqual(
            step_business_days("2024-01-05", 7, ["2024-01-10"]),
            add_business_days("2024-01-05", 7, ["2024-01-10"]),
        )

    def test_negative_matches_subtract(self) -> None:
        self.assertEqual(
            step_business_days("2024-01-19", -7, ["2024-01-10"]),
            subtract_business_days("2024-01-19", 7, ["2024-01-10"]),
        )

    def test_zero_returns_start(self) -> None:
        self.assertEqual(step_business_days("2024-01-13", 0), "2024-01-13")

    def test_forward_then_backward_round_trip(self) -> None:
        holidays = ["2024-01-10", "2024-01-16"]
        forward = step_business_days("2024-01-08", 6, holidays)
        self.assertEqual(step_business_days(forward, -6, holidays), "2024-01-08")

    def test_rejects_non_integer_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            step_business_days("2024-01-08", 1.5)  # type: ignore[arg-type]

    def test_rejects_bool_days(self) -> None:
        with self.assertRaises(BusinessDayError):
            step_business_days("2024-01-08", True)  # type: ignore[arg-type]

    def test_rejects_invalid_start(self) -> None:
        with self.assertRaises(BusinessDayError):
            step_business_days("", 1)


if __name__ == "__main__":
    unittest.main()
