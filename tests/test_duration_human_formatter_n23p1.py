import unittest

from repo_ready.duration_human_formatter_n23p1 import (
    SECONDS_PER_UNIT,
    format_duration,
    parse_duration,
)


class TestFormatDuration(unittest.TestCase):
    def test_zero(self) -> None:
        self.assertEqual(format_duration(0), "0s")

    def test_seconds_only(self) -> None:
        self.assertEqual(format_duration(1), "1s")
        self.assertEqual(format_duration(59), "59s")

    def test_minutes_boundary(self) -> None:
        self.assertEqual(format_duration(60), "1m")
        self.assertEqual(format_duration(61), "1m 1s")

    def test_hours_boundary(self) -> None:
        self.assertEqual(format_duration(3599), "59m 59s")
        self.assertEqual(format_duration(3600), "1h")

    def test_days_boundary(self) -> None:
        self.assertEqual(format_duration(86399), "23h 59m 59s")
        self.assertEqual(format_duration(86400), "1d")

    def test_full_example(self) -> None:
        self.assertEqual(format_duration(93784), "1d 2h 3m 4s")

    def test_zero_units_omitted(self) -> None:
        self.assertEqual(format_duration(86400 + 4), "1d 4s")
        self.assertEqual(format_duration(2 * 86400 + 3600), "2d 1h")
        self.assertEqual(format_duration(5 * 60 + 7), "5m 7s")

    def test_large_value_days_not_capped(self) -> None:
        self.assertEqual(format_duration(400 * 86400), "400d")

    def test_output_is_deterministic(self) -> None:
        first = [format_duration(n) for n in range(0, 5000, 37)]
        second = [format_duration(n) for n in range(0, 5000, 37)]
        self.assertEqual(first, second)

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            format_duration(1.5)  # type: ignore[arg-type]

    def test_rejects_whole_float(self) -> None:
        with self.assertRaises(TypeError):
            format_duration(60.0)  # type: ignore[arg-type]

    def test_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            format_duration(True)  # type: ignore[arg-type]

    def test_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            format_duration("60")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            format_duration(None)  # type: ignore[arg-type]


class TestParseDuration(unittest.TestCase):
    def test_full_example(self) -> None:
        self.assertEqual(parse_duration("1d 2h 3m 4s"), 93784)

    def test_zero(self) -> None:
        self.assertEqual(parse_duration("0s"), 0)

    def test_single_units(self) -> None:
        self.assertEqual(parse_duration("1d"), 86400)
        self.assertEqual(parse_duration("1h"), 3600)
        self.assertEqual(parse_duration("1m"), 60)
        self.assertEqual(parse_duration("1s"), 1)

    def test_any_order_accepted(self) -> None:
        self.assertEqual(parse_duration("4s 3m 2h 1d"), 93784)

    def test_extra_whitespace_accepted(self) -> None:
        self.assertEqual(parse_duration("  1d\t2h \n 3m 4s  "), 93784)

    def test_large_counts(self) -> None:
        self.assertEqual(parse_duration("400d"), 400 * 86400)
        self.assertEqual(parse_duration("0d 0h 0m 90s"), 90)

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("")

    def test_rejects_whitespace_only(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("   ")

    def test_rejects_unknown_unit(self) -> None:
        for text in ("5w", "5x", "5y", "5ms"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_duration(text)

    def test_rejects_uppercase_unit(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("1D")

    def test_rejects_missing_count(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("h")

    def test_rejects_missing_unit(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("15")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("-1s")

    def test_rejects_fraction(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("1.5m")

    def test_rejects_glued_tokens(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("1d2h")

    def test_rejects_duplicate_unit(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("1h 2h")

    def test_rejects_non_string(self) -> None:
        for value in (None, 60, b"1m"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_duration(value)  # type: ignore[arg-type]

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("\u0661m")


class TestRoundTrip(unittest.TestCase):
    def test_round_trip_range(self) -> None:
        for n in range(0, 200_000, 7):
            with self.subTest(n=n):
                self.assertEqual(parse_duration(format_duration(n)), n)

    def test_round_trip_boundaries(self) -> None:
        for unit_seconds in SECONDS_PER_UNIT.values():
            for n in (unit_seconds - 1, unit_seconds, unit_seconds + 1):
                with self.subTest(n=n):
                    self.assertEqual(parse_duration(format_duration(n)), n)

    def test_round_trip_large(self) -> None:
        n = 10**12 + 12345
        self.assertEqual(parse_duration(format_duration(n)), n)


if __name__ == "__main__":
    unittest.main()
