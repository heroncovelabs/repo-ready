import unittest

from repo_ready.iso8601_duration_parser_a23p1 import parse_iso8601_duration


class TestValidDurations(unittest.TestCase):
    def test_full_duration(self) -> None:
        self.assertEqual(parse_iso8601_duration("P1DT2H3M4S"), 93784)

    def test_time_only_components(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT1H"), 3600)
        self.assertEqual(parse_iso8601_duration("PT1M"), 60)
        self.assertEqual(parse_iso8601_duration("PT1S"), 1)
        self.assertEqual(parse_iso8601_duration("PT90M"), 5400)
        self.assertEqual(parse_iso8601_duration("PT3661S"), 3661)

    def test_date_only_components(self) -> None:
        self.assertEqual(parse_iso8601_duration("P1D"), 86400)
        self.assertEqual(parse_iso8601_duration("P10D"), 864000)

    def test_days_and_time_combinations(self) -> None:
        self.assertEqual(parse_iso8601_duration("P2DT3H"), 2 * 86400 + 3 * 3600)
        self.assertEqual(parse_iso8601_duration("P1DT30S"), 86400 + 30)
        self.assertEqual(parse_iso8601_duration("P1DT5M"), 86400 + 300)

    def test_zero_values(self) -> None:
        self.assertEqual(parse_iso8601_duration("P0D"), 0)
        self.assertEqual(parse_iso8601_duration("PT0S"), 0)
        self.assertEqual(parse_iso8601_duration("P0DT0H0M0S"), 0)

    def test_leading_zeros_are_decimal(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT007S"), 7)
        self.assertEqual(parse_iso8601_duration("PT010M"), 600)

    def test_large_values_are_exact(self) -> None:
        self.assertEqual(
            parse_iso8601_duration("P100000000000000000000DT1S"),
            100000000000000000000 * 86400 + 1,
        )

    def test_overflowing_units_are_normalised_not_rejected(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT120M"), 7200)
        self.assertEqual(parse_iso8601_duration("PT100S"), 100)

    def test_deterministic(self) -> None:
        self.assertEqual(
            parse_iso8601_duration("P1DT2H"), parse_iso8601_duration("P1DT2H")
        )


class TestInvalidDurations(unittest.TestCase):
    def assertRejects(self, text: str, pattern: str) -> None:
        with self.assertRaisesRegex(ValueError, pattern):
            parse_iso8601_duration(text)

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 60, b"PT1S"):
            with self.assertRaises(TypeError):
                parse_iso8601_duration(value)  # type: ignore[arg-type]

    def test_empty_string(self) -> None:
        self.assertRejects("", "empty")

    def test_no_components(self) -> None:
        self.assertRejects("P", "no components")

    def test_empty_time_part(self) -> None:
        self.assertRejects("PT", "invalid")
        self.assertRejects("P1DT", "invalid")

    def test_negative_durations(self) -> None:
        for text in ("-P1D", "PT-1S", "P-1DT2H", "-PT1S"):
            self.assertRejects(text, "signed")

    def test_explicit_plus_sign(self) -> None:
        self.assertRejects("+PT1S", "signed")
        self.assertRejects("PT+1S", "signed")

    def test_fractional_components(self) -> None:
        self.assertRejects("PT1.5S", "fractional")
        self.assertRejects("PT1,5S", "fractional")
        self.assertRejects("P0.5D", "fractional")

    def test_years_months_and_weeks_are_ambiguous(self) -> None:
        self.assertRejects("P1Y", "ambiguous")
        self.assertRejects("P1M", "ambiguous")
        self.assertRejects("P1W", "ambiguous")
        self.assertRejects("P1Y2M3DT4H", "ambiguous")

    def test_months_in_time_part_are_minutes_not_months(self) -> None:
        self.assertEqual(parse_iso8601_duration("PT1M"), 60)
        self.assertRejects("P1MT1M", "ambiguous")

    def test_time_designators_require_t(self) -> None:
        self.assertRejects("P1H", "invalid")
        self.assertRejects("P1M1S", "ambiguous")
        self.assertRejects("P1S", "invalid")
        self.assertRejects("P1D1H", "invalid")

    def test_components_out_of_order(self) -> None:
        self.assertRejects("PT1M1H", "invalid")
        self.assertRejects("PT1S1M", "invalid")
        self.assertRejects("P1DT1S1H", "invalid")

    def test_repeated_components(self) -> None:
        self.assertRejects("PT1H1H", "invalid")
        self.assertRejects("P1D2D", "invalid")

    def test_missing_number_before_designator(self) -> None:
        self.assertRejects("PTS", "invalid")
        self.assertRejects("PD", "invalid")

    def test_missing_designator_after_number(self) -> None:
        self.assertRejects("PT5", "invalid")
        self.assertRejects("P5", "invalid")

    def test_lowercase_is_rejected(self) -> None:
        self.assertRejects("pt1s", "invalid")
        self.assertRejects("P1d", "invalid")

    def test_whitespace_is_rejected(self) -> None:
        self.assertRejects(" PT1S", "invalid")
        self.assertRejects("PT1S\n", "invalid")
        self.assertRejects("PT 1S", "invalid")

    def test_non_ascii_digits_are_rejected(self) -> None:
        self.assertRejects("PT\u0661S", "invalid")

    def test_garbage_text(self) -> None:
        self.assertRejects("hello", "invalid")
        self.assertRejects("PT1S;", "invalid")


if __name__ == "__main__":
    unittest.main()
