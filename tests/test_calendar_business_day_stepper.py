import unittest

from repo_ready.calendar_business_day_stepper import (
    is_business_day,
    parse_iso_date,
    step_business_days,
)


class TestStepper(unittest.TestCase):
    def test_forward_simple(self) -> None:
        self.assertEqual(step_business_days("2024-01-01", 1), "2024-01-02")

    def test_forward_over_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-05", 1), "2024-01-08")
        self.assertEqual(step_business_days("2024-01-05", 5), "2024-01-12")

    def test_backward_over_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-08", -1), "2024-01-05")

    def test_zero(self) -> None:
        self.assertEqual(step_business_days("2024-01-06", 0), "2024-01-06")

    def test_start_on_weekend(self) -> None:
        self.assertEqual(step_business_days("2024-01-06", 1), "2024-01-08")
        self.assertEqual(step_business_days("2024-01-07", -1), "2024-01-05")

    def test_holidays_skipped(self) -> None:
        h = ["2024-01-02", "2024-01-03"]
        self.assertEqual(step_business_days("2024-01-01", 1, h), "2024-01-04")
        self.assertEqual(step_business_days("2024-01-04", -1, h), "2024-01-01")

    def test_holiday_on_weekend_and_duplicates(self) -> None:
        h = ["2024-01-06", "2024-01-06"]
        self.assertEqual(step_business_days("2024-01-05", 1, h), "2024-01-08")

    def test_year_boundary_and_leap(self) -> None:
        self.assertEqual(step_business_days("2023-12-29", 1), "2024-01-01")
        self.assertEqual(step_business_days("2024-02-28", 2), "2024-03-01")

    def test_holidays_generator(self) -> None:
        self.assertEqual(
            step_business_days("2024-01-01", 1, (d for d in ["2024-01-02"])),
            "2024-01-03",
        )

    def test_is_business_day(self) -> None:
        self.assertTrue(is_business_day("2024-01-02"))
        self.assertFalse(is_business_day("2024-01-06"))
        self.assertFalse(is_business_day("2024-01-02", ["2024-01-02"]))

    def test_parse(self) -> None:
        self.assertEqual(parse_iso_date("2024-02-29").day, 29)

    def test_invalid_dates(self) -> None:
        for bad in ["", "2024-1-1", "2023-02-29", "2024-13-01", " 2024-01-01",
                    "20240101", "2024-01-01T00:00", "2024-01-01\n"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    step_business_days(bad, 1)

    def test_invalid_holiday(self) -> None:
        with self.assertRaises(ValueError):
            step_business_days("2024-01-01", 1, ["nope"])
        with self.assertRaises(TypeError):
            step_business_days("2024-01-01", 1, [20240102])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            step_business_days("2024-01-01", 1, "2024-01-02")

    def test_invalid_types(self) -> None:
        with self.assertRaises(TypeError):
            step_business_days(20240101, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            step_business_days("2024-01-01", 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            step_business_days("2024-01-01", True)

    def test_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            step_business_days("9999-12-31", 1)
        with self.assertRaises(ValueError):
            step_business_days("0001-01-01", -1)


if __name__ == "__main__":
    unittest.main()
