import unittest

from repo_ready.iso8601_duration_parser_n23p1 import (
    DurationParseError,
    parse_duration,
)


class TestParseDurationHappyPaths(unittest.TestCase):
    def test_single_components(self) -> None:
        cases = {
            "P1D": 86400,
            "PT1H": 3600,
            "PT1M": 60,
            "PT1S": 1,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text), expected)

    def test_all_components(self) -> None:
        self.assertEqual(parse_duration("P1DT2H3M4S"), 86400 + 7200 + 180 + 4)

    def test_partial_time_components(self) -> None:
        cases = {
            "PT1H30M": 5400,
            "PT1H5S": 3605,
            "PT2M30S": 150,
            "P2DT12H": 2 * 86400 + 12 * 3600,
            "P3DT45S": 3 * 86400 + 45,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text), expected)

    def test_returns_int(self) -> None:
        self.assertIs(type(parse_duration("PT90S")), int)


class TestParseDurationEdgeCases(unittest.TestCase):
    def test_zero_values(self) -> None:
        for text in ("P0D", "PT0S", "PT0H0M0S", "P0DT0H0M0S"):
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text), 0)

    def test_values_exceeding_carry_over_are_not_normalised_away(self) -> None:
        self.assertEqual(parse_duration("PT25H"), 90000)
        self.assertEqual(parse_duration("PT90M"), 5400)
        self.assertEqual(parse_duration("PT3600S"), 3600)

    def test_leading_zeros(self) -> None:
        self.assertEqual(parse_duration("PT007S"), 7)
        self.assertEqual(parse_duration("P01D"), 86400)

    def test_large_values_are_exact(self) -> None:
        days = 10**20
        self.assertEqual(parse_duration(f"P{days}D"), days * 86400)
        self.assertEqual(
            parse_duration("PT99999999999999999999S"), 99999999999999999999
        )

    def test_deterministic(self) -> None:
        results = {parse_duration("P1DT1H1M1S") for _ in range(5)}
        self.assertEqual(results, {90061})


class TestParseDurationErrors(unittest.TestCase):
    def assertRejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(DurationParseError) as ctx:
            parse_duration(text)
        self.assertIn(fragment, str(ctx.exception))
        self.assertIn(repr(text), str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DurationParseError, ValueError))

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 60, 1.5, b"PT1S", ["PT1S"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_duration(value)  # type: ignore[arg-type]

    def test_empty(self) -> None:
        self.assertRejected("", "empty")

    def test_no_components(self) -> None:
        self.assertRejected("P", "no components")
        self.assertRejected("PT", "no components")

    def test_dangling_time_designator(self) -> None:
        self.assertRejected("P1DT", "'T' must be followed")

    def test_signed_durations(self) -> None:
        self.assertRejected("-PT1S", "signed")
        self.assertRejected("+PT1S", "signed")

    def test_negative_components(self) -> None:
        for text in ("P-1D", "PT-1H", "PT-5M", "PT-1S", "P1DT-1S"):
            with self.subTest(text=text):
                self.assertRejected(text, "negative")

    def test_fractional_components(self) -> None:
        for text in ("PT1.5S", "PT0,5S", "P1.5D", "PT.5S"):
            with self.subTest(text=text):
                self.assertRejected(text, "fractional")

    def test_ambiguous_year_and_month(self) -> None:
        for text in ("P1Y", "P1M", "P1Y2M3D", "P1MT1H"):
            with self.subTest(text=text):
                self.assertRejected(text, "ambiguous")

    def test_weeks_unsupported(self) -> None:
        self.assertRejected("P1W", "week")

    def test_whitespace(self) -> None:
        for text in (" PT1S", "PT1S ", "PT1S\n", "\tP1D"):
            with self.subTest(text=text):
                self.assertRejected(text, "whitespace")

    def test_missing_prefix(self) -> None:
        for text in ("1D", "T1H", "1H", "p1d", "pt1s"):
            with self.subTest(text=text):
                self.assertRejected(text, "must start with 'P'")

    def test_malformed(self) -> None:
        cases = (
            "PT1h",  # lower-case designator
            "P1H",  # time component without 'T'
            "PT1D",  # date component after 'T'
            "PT1S1M",  # out of order
            "PT1M1H",
            "PT1H1H",  # duplicated component
            "P1D1D",
            "PTS",  # designator without value
            "PD",
            "PT1",  # value without designator
            "P1",
            "PT1H 1M",  # internal whitespace
            "PT1X",  # unknown designator
            "PT١S",  # non-ASCII digit
            "P1DTT1S",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertRejected(text, "malformed")


if __name__ == "__main__":
    unittest.main()
