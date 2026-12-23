import unittest
from datetime import date

from repo_ready.calendar_business_day_stepper_m23p1 import (
    add_business_days,
    is_business_day,
    parse_iso_date,
    subtract_business_days,
)

# 2024-01-01 is a Monday; 2024-01-06/07 are the first weekend of the year.


class TestParseIsoDate(unittest.TestCase):
    def test_valid_dates(self) -> None:
        self.assertEqual(parse_iso_date("2024-01-01"), date(2024, 1, 1))
        self.assertEqual(parse_iso_date("2024-02-29"), date(2024, 2, 29))
        self.assertEqual(parse_iso_date("0001-01-01"), date.min)
        self.assertEqual(parse_iso_date("9999-12-31"), date.max)

    def test_rejects_non_string(self) -> None:
        for value in (None, 20240101, date(2024, 1, 1), b"2024-01-01"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_iso_date(value)  # type: ignore[arg-type]

    def test_rejects_malformed_strings(self) -> None:
        for value in (
            "",
            "2024-1-01",
            "20240101",
            "2024/01/01",
            " 2024-01-01",
            "2024-01-01 ",
            "2024-01-01T00:00",
            "2024-W01-1",
            "２０２４-01-01",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_iso_date(value)

    def test_rejects_impossible_dates(self) -> None:
        for value in ("2023-02-29", "2024-13-01", "2024-00-10", "2024-04-31", "0000-01-01"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_iso_date(value)


class TestIsBusinessDay(unittest.TestCase):
    def test_weekdays_and_weekends(self) -> None:
        expected = {
            "2024-01-01": True,
            "2024-01-02": True,
            "2024-01-03": True,
            "2024-01-04": True,
            "2024-01-05": True,
            "2024-01-06": False,
            "2024-01-07": False,
        }
        for day, result in expected.items():
            with self.subTest(day=day):
                self.assertIs(is_business_day(day), result)

    def test_holidays_are_not_business_days(self) -> None:
        self.assertFalse(is_business_day("2024-12-25", {"2024-12-25"}))
        self.assertTrue(is_business_day("2024-12-24", {"2024-12-25"}))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            is_business_day("2024-02-30")
        with self.assertRaises(TypeError):
            is_business_day("2024-01-01", "2024-01-01")
        with self.assertRaises(ValueError):
            is_business_day("2024-01-01", ["not-a-date"])


class TestAddBusinessDays(unittest.TestCase):
    def test_within_week(self) -> None:
        self.assertEqual(add_business_days("2024-01-01", 1), "2024-01-02")
        self.assertEqual(add_business_days("2024-01-01", 4), "2024-01-05")

    def test_skips_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-01", 5), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-01", 10), "2024-01-15")

    def test_zero_days_returns_start_unchanged(self) -> None:
        self.assertEqual(add_business_days("2024-01-03", 0), "2024-01-03")
        self.assertEqual(add_business_days("2024-01-06", 0), "2024-01-06")
        self.assertEqual(add_business_days("2024-12-25", 0, ["2024-12-25"]), "2024-12-25")

    def test_start_on_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-06", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-07", 1), "2024-01-08")
        self.assertEqual(add_business_days("2024-01-06", -1), "2024-01-05")

    def test_negative_days_step_backwards(self) -> None:
        self.assertEqual(add_business_days("2024-01-08", -1), "2024-01-05")
        self.assertEqual(add_business_days("2024-01-15", -10), "2024-01-01")

    def test_skips_holidays(self) -> None:
        holidays = ["2024-12-25", "2024-12-26", "2025-01-01"]
        self.assertEqual(add_business_days("2024-12-24", 1, holidays), "2024-12-27")
        self.assertEqual(add_business_days("2024-12-24", 4, holidays), "2025-01-02")
        self.assertEqual(add_business_days("2025-01-02", -4, holidays), "2024-12-24")

    def test_holiday_on_weekend_has_no_extra_effect(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1, ["2024-01-06"]), "2024-01-08")

    def test_holiday_adjacent_to_weekend(self) -> None:
        self.assertEqual(add_business_days("2024-01-05", 1, ["2024-01-08"]), "2024-01-09")
        self.assertEqual(add_business_days("2024-01-08", -1, ["2024-01-05"]), "2024-01-04")

    def test_start_on_holiday_is_not_counted(self) -> None:
        self.assertEqual(add_business_days("2024-12-25", 1, ["2024-12-25"]), "2024-12-26")

    def test_holidays_accept_any_iterable_and_duplicates(self) -> None:
        expected = "2024-12-27"
        for holidays in (
            ["2024-12-25", "2024-12-26"],
            ("2024-12-26", "2024-12-25"),
            {"2024-12-25", "2024-12-26"},
            frozenset({"2024-12-25", "2024-12-26"}),
            iter(["2024-12-25", "2024-12-26", "2024-12-25"]),
            (d for d in ["2024-12-25", "2024-12-26"]),
        ):
            with self.subTest(holidays=holidays):
                self.assertEqual(add_business_days("2024-12-24", 1, holidays), expected)

    def test_leap_year_and_year_boundary(self) -> None:
        self.assertEqual(add_business_days("2024-02-28", 1), "2024-02-29")
        self.assertEqual(add_business_days("2024-02-29", 1), "2024-03-01")
        self.assertEqual(add_business_days("2023-12-29", 1), "2024-01-01")

    def test_large_step(self) -> None:
        # 52 full weeks of 5 business days each.
        self.assertEqual(add_business_days("2024-01-01", 260), "2024-12-30")
        self.assertEqual(add_business_days("2024-12-30", -260), "2024-01-01")

    def test_round_trip(self) -> None:
        holidays = ["2024-03-29", "2024-04-01"]
        for days in range(0, 30):
            with self.subTest(days=days):
                forward = add_business_days("2024-03-25", days, holidays)
                self.assertEqual(add_business_days(forward, -days, holidays), "2024-03-25")

    def test_deterministic(self) -> None:
        results = {add_business_days("2024-12-20", 7, {"2024-12-25", "2024-12-26"}) for _ in range(5)}
        self.assertEqual(results, {"2025-01-02"})

    def test_out_of_range_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            add_business_days("9999-12-31", 1)
        with self.assertRaises(ValueError):
            add_business_days("0001-01-01", -1)

    def test_invalid_start(self) -> None:
        with self.assertRaises(TypeError):
            add_business_days(None, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            add_business_days("2024-02-30", 1)

    def test_invalid_days(self) -> None:
        for days in (1.0, "1", None, True, False):
            with self.subTest(days=days), self.assertRaises(TypeError):
                add_business_days("2024-01-01", days)  # type: ignore[arg-type]

    def test_invalid_holidays(self) -> None:
        with self.assertRaises(TypeError):
            add_business_days("2024-01-01", 1, "2024-01-02")
        with self.assertRaises(TypeError):
            add_business_days("2024-01-01", 1, 42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            add_business_days("2024-01-01", 1, [date(2024, 1, 2)])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            add_business_days("2024-01-01", 1, ["2024-01-32"])


class TestSubtractBusinessDays(unittest.TestCase):
    def test_skips_weekend(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-08", 1), "2024-01-05")
        self.assertEqual(subtract_business_days("2024-01-08", 5), "2024-01-01")

    def test_skips_holidays(self) -> None:
        holidays = {"2024-12-25", "2024-12-26"}
        self.assertEqual(subtract_business_days("2024-12-27", 1, holidays), "2024-12-24")

    def test_zero_and_negative(self) -> None:
        self.assertEqual(subtract_business_days("2024-01-06", 0), "2024-01-06")
        self.assertEqual(subtract_business_days("2024-01-05", -1), "2024-01-08")

    def test_mirrors_add(self) -> None:
        holidays = ["2024-07-04"]
        for days in range(-15, 16):
            with self.subTest(days=days):
                self.assertEqual(
                    subtract_business_days("2024-07-01", days, holidays),
                    add_business_days("2024-07-01", -days, holidays),
                )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            subtract_business_days("2024-01-08", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subtract_business_days("2024-01-08", True)
        with self.assertRaises(ValueError):
            subtract_business_days("2024-1-8", 1)
        with self.assertRaises(ValueError):
            subtract_business_days("0001-01-01", 1)


if __name__ == "__main__":
    unittest.main()
