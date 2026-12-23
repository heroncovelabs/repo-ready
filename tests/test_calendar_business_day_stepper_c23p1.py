import unittest
from datetime import date

from repo_ready.calendar_business_day_stepper_c23p1 import (
    add_business_days,
    is_business_day,
    parse_holidays,
    parse_iso_date,
    subtract_business_days,
)


class TestParseIsoDate(unittest.TestCase):
    def test_parses_valid_dates(self) -> None:
        self.assertEqual(parse_iso_date("2024-01-01"), date(2024, 1, 1))
        self.assertEqual(parse_iso_date("2024-02-29"), date(2024, 2, 29))
        self.assertEqual(parse_iso_date("0001-01-01"), date.min)
        self.assertEqual(parse_iso_date("9999-12-31"), date.max)

    def test_rejects_malformed_strings(self) -> None:
        for value in (
            "",
            "2024-1-01",
            "20240101",
            "2024/01/01",
            " 2024-01-01",
            "2024-01-01T00:00",
            "2024-W01-1",
            "２０２４-01-01",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_iso_date(value)

    def test_rejects_impossible_dates(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-04-31", "0000-01-01"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_iso_date(value)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 20240101, date(2024, 1, 1), b"2024-01-01"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_iso_date(value)  # type: ignore[arg-type]


class TestParseHolidays(unittest.TestCase):
    def test_parses_and_deduplicates(self) -> None:
        self.assertEqual(
            parse_holidays(["2024-12-25", "2024-12-25", "2025-01-01"]),
            frozenset({date(2024, 12, 25), date(2025, 1, 1)}),
        )

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(parse_holidays(()), frozenset())
        self.assertEqual(
            parse_holidays(d for d in ["2024-07-04"]),
            frozenset({date(2024, 7, 4)}),
        )

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_holidays("2024-12-25")

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(ValueError):
            parse_holidays(None)  # type: ignore[arg-type]

    def test_rejects_invalid_entries(self) -> None:
        with self.assertRaises(ValueError):
            parse_holidays(["2024-12-25", "not-a-date"])


class TestIsBusinessDay(unittest.TestCase):
    def test_weekdays_and_weekends(self) -> None:
        expected = {
            "2024-01-01": True,  # Monday
            "2024-01-05": True,  # Friday
            "2024-01-06": False,  # Saturday
            "2024-01-07": False,  # Sunday
        }
        for day, result in expected.items():
            with self.subTest(day=day):
                self.assertIs(is_business_day(day), result)

    def test_holiday_is_not_business_day(self) -> None:
        self.assertFalse(is_business_day("2024-12-25", ["2024-12-25"]))
        self.assertTrue(is_business_day("2024-12-24", ["2024-12-25"]))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            is_business_day("2024-02-30")
        with self.assertRaises(ValueError):
            is_business_day("2024-01-01", ["bad"])


class TestAddBusinessDays(unittest.TestCase):
    def test_within_week(self) -> None:
        self.assertEqual(add_business_days("2024-01-01", 1), "2024-01-02")
        self.assertEqual(add_business_days("2024-01-01", 4), "2024-01-05")

    def test_skips_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-01", 5), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-01", 10), "2024-01-15")

    def test_start_on_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-06", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-07", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-06", -1), "2024-01-05")

    def test_zero_returns_start_unchanged(self) -> None:
        self.assertEqual(add_business_days("2024-01-03", 0), "2024-01-03")
        self.assertEqual(add_business_days("2024-01-06", 0), "2024-01-06")
        self.assertEqual(
            add_business_days("2024-12-25", 0, ["2024-12-25"]), "2024-12-25"
        )

    def test_skips_holidays(self) -> None:
        holidays = ["2024-12-25", "2025-01-01"]
        self.assertEqual(add_business_days("2024-12-24", 1, holidays), "2024-12-26")
        self.assertEqual(add_business_days("2024-12-31", 1, holidays), "2025-01-02")
        self.assertEqual(add_business_days("2024-12-20", 5, holidays), "2024-12-30")

    def test_holiday_on_weekend_has_no_extra_effect(self) -> None:
        self.assertEqual(
            add_business_days("2024-01-05", 1, ["2024-01-06"]), "2024-01-08"
        )

    def test_consecutive_holidays_and_weekend(self) -> None:
        holidays = ["2024-01-08", "2024-01-09", "2024-01-10"]
        self.assertEqual(add_business_days("2024-01-05", 1, holidays), "2024-01-11")

    def test_negative_days_step_backward(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", -1), "2024-01-05")
        self.assertEqual(
            add_business_days("2025-01-02", -1, ["2025-01-01"]), "2024-12-31"
        )

    def test_crosses_leap_day_and_year(self) -> None:
        self.assertEqual(add_business_days("2024-02-28", 1), "2024-02-29")
        self.assertEqual(add_business_days("2023-12-29", 1), "2024-01-01")

    def test_large_offset(self) -> None:
        # 2024 has 262 weekdays; 2024-01-01 + 262 lands on the first weekday of 2025.
        self.assertEqual(add_business_days("2024-01-01", 262), "2025-01-01")

    def test_is_deterministic(self) -> None:
        holidays = ["2024-12-25", "2025-01-01"]
        results = {add_business_days("2024-12-20", 7, holidays) for _ in range(5)}
        self.assertEqual(results, {"2025-01-02"})

    def test_rejects_invalid_days(self) -> None:
        for days in (1.0, "1", None, True, False):
            with self.subTest(days=days):
                with self.assertRaises(ValueError):
                    add_business_days("2024-01-01", days)  # type: ignore[arg-type]

    def test_rejects_invalid_start(self) -> None:
        for start in ("2024-02-30", "01/01/2024", None):
            with self.subTest(start=start):
                with self.assertRaises(ValueError):
                    add_business_days(start, 1)  # type: ignore[arg-type]

    def test_rejects_invalid_holidays(self) -> None:
        with self.assertRaises(ValueError):
            add_business_days("2024-01-01", 1, "2024-01-02")
        with self.assertRaises(ValueError):
            add_business_days("2024-01-01", 1, ["2024-1-2"])

    def test_rejects_out_of_range_result(self) -> None:
        with self.assertRaises(ValueError):
            add_business_days("9999-12-31", 1)
        with self.assertRaises(ValueError):
            add_business_days("0001-01-01", -1)


class TestSubtractBusinessDays(unittest.TestCase):
    def test_skips_weekend(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-08", 1), "2024-01-05")
        self.assertEqual(subtract_business_days("2024-01-15", 10), "2024-01-01")

    def test_skips_holidays(self) -> None:
        holidays = ["2024-12-25"]
        self.assertEqual(
            subtract_business_days("2024-12-26", 1, holidays), "2024-12-24"
        )

    def test_negative_days_step_forward(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-05", -1), "2024-01-08")

    def test_zero_returns_start_unchanged(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-07", 0), "2024-01-07")

    def test_round_trip_from_business_day(self) -> None:
        holidays = ["2024-12-25", "2025-01-01"]
        for days in range(0, 15):
            with self.subTest(days=days):
                forward = add_business_days("2024-12-20", days, holidays)
                self.assertEqual(
                    subtract_business_days(forward, days, holidays), "2024-12-20"
                )

    def test_rejects_invalid_days(self) -> None:
        for days in (2.5, "3", True):
            with self.subTest(days=days):
                with self.assertRaises(ValueError):
                    subtract_business_days("2024-01-08", days)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
