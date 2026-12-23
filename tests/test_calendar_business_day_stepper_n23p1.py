import unittest

from repo_ready.calendar_business_day_stepper_n23p1 import (
    is_business_day,
    parse_holidays,
    parse_iso_date,
    step_business_days,
)


class TestStepper(unittest.TestCase):
    def test_add_skips_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-05", 1), "2024-01-08")
        self.assertEqual(step_business_days("2024-01-03", 5), "2024-01-10")

    def test_subtract_skips_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-08", -1), "2024-01-05")

    def test_zero_returns_start(self) -> None:
        self.assertEqual(step_business_days("2024-01-06", 0), "2024-01-06")

    def test_start_on_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-06", 1), "2024-01-08")
        self.assertEqual(step_business_days("2024-01-07", -1), "2024-01-05")

    def test_holidays_skipped(self) -> None:
        self.assertEqual(
            step_business_days("2024-01-05", 1, ["2024-01-08"]), "2024-01-09"
        )
        self.assertEqual(
            step_business_days("2024-01-09", -1, {"2024-01-08"}), "2024-01-05"
        )

    def test_holiday_on_weekend_harmless(self) -> None:
        self.assertEqual(
            step_business_days("2024-01-05", 1, ["2024-01-06"]), "2024-01-08"
        )

    def test_roundtrip_and_year_boundary(self) -> None:
        self.assertEqual(step_business_days("2023-12-29", 1), "2024-01-01")
        self.assertEqual(step_business_days("2024-01-01", -1), "2023-12-29")

    def test_leap_day(self) -> None:
        self.assertEqual(step_business_days("2024-02-28", 1), "2024-02-29")

    def test_is_business_day(self) -> None:
        self.assertTrue(is_business_day("2024-01-08"))
        self.assertFalse(is_business_day("2024-01-06"))
        self.assertFalse(is_business_day("2024-01-08", ["2024-01-08"]))

    def test_deterministic_holiday_order(self) -> None:
        a = step_business_days("2024-01-05", 2, ["2024-01-08", "2024-01-09"])
        b = step_business_days("2024-01-05", 2, ["2024-01-09", "2024-01-08"])
        self.assertEqual(a, b)
        self.assertEqual(a, "2024-01-11")

    def test_parse_holidays(self) -> None:
        self.assertEqual(parse_holidays(None), frozenset())
        self.assertEqual(len(parse_holidays(["2024-01-01", "2024-01-01"])), 1)

    def test_invalid_dates(self) -> None:
        for bad in ["", "2024-1-5", "2024-13-01", "2023-02-29", "20240105",
                    "abcd-ef-gh", " 2024-01-05", "2024-01-05 "]:
            with self.assertRaises(ValueError, msg=bad):
                parse_iso_date(bad)
            with self.assertRaises(ValueError, msg=bad):
                step_business_days(bad, 1)

    def test_invalid_holiday(self) -> None:
        with self.assertRaises(ValueError):
            step_business_days("2024-01-05", 1, ["nope"])
        with self.assertRaises(TypeError):
            step_business_days("2024-01-05", 1, "2024-01-08")
        with self.assertRaises(TypeError):
            step_business_days("2024-01-05", 1, [20240108])  # type: ignore[list-item]

    def test_invalid_types(self) -> None:
        with self.assertRaises(TypeError):
            step_business_days("2024-01-05", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            step_business_days("2024-01-05", True)
        with self.assertRaises(TypeError):
            step_business_days(20240105, 1)  # type: ignore[arg-type]

    def test_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            step_business_days("9999-12-31", 1)
        with self.assertRaises(ValueError):
            step_business_days("0001-01-01", -1)


if __name__ == "__main__":
    unittest.main()
