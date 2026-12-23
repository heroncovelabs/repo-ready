import sys
import unittest

from repo_ready.iso8601_duration_parser_m23p1 import (
    DurationParseError,
    parse_duration,
)


class TestValidDurations(unittest.TestCase):
    def assert_durations(self, expected: dict[str, int]) -> None:
        for text, seconds in expected.items():
            with self.subTest(text=text):
                result = parse_duration(text)
                self.assertIs(type(result), int)
                self.assertEqual(result, seconds)

    def test_single_components(self) -> None:
        self.assert_durations(
            {"P1D": 86400, "PT1H": 3600, "PT1M": 60, "PT1S": 1}
        )

    def test_combined_components(self) -> None:
        self.assert_durations(
            {
                "P1DT2H3M4S": 93784,
                "P2DT5S": 172805,
                "PT1H30S": 3630,
                "PT2H5M": 7500,
                "P1DT1M": 86460,
            }
        )

    def test_zero_leading_zeros_and_overflowing_values(self) -> None:
        self.assert_durations(
            {
                "P0D": 0,
                "PT0S": 0,
                "P0DT0H0M0S": 0,
                "PT007S": 7,
                "PT90M": 5400,
                "PT36H": 129600,
                "PT86401S": 86401,
            }
        )

    def test_large_values_are_exact(self) -> None:
        self.assert_durations(
            {
                "PT9007199254740993S": 9007199254740993,
                "P1000000000000000000D": 86400 * 10**18,
            }
        )


class TestInvalidDurations(unittest.TestCase):
    def assert_rejected(self, *texts: str) -> None:
        for text in texts:
            with self.subTest(text=text):
                with self.assertRaises(DurationParseError):
                    parse_duration(text)

    def test_empty_or_missing_components(self) -> None:
        self.assert_rejected("", "P", "PT", "P1DT", "T1H", "1D", "PD", "PTS", "P1")

    def test_negative_and_signed(self) -> None:
        self.assert_rejected(
            "-P1D", "P-1D", "PT-1H", "PT1H-1M", "PT-0S", "+P1D", "P+1D"
        )

    def test_ambiguous_or_unsupported_designators(self) -> None:
        self.assert_rejected("P1Y", "P1M", "P1W", "P1Y1D", "P1M1DT1H")

    def test_fractions(self) -> None:
        self.assert_rejected("PT1.5S", "PT1,5S", "P0.5D", "PT.5S", "PT1e3S")

    def test_order_repetition_and_placement(self) -> None:
        self.assert_rejected(
            "PT1S1M",
            "PT1M1H",
            "PT1H1H",
            "P1D1D",
            "P1H",
            "PT1D",
            "P1DT1HT1M",
            "PT1H5",
        )

    def test_case_whitespace_and_non_ascii_digits(self) -> None:
        self.assert_rejected(
            "p1d",
            "Pt1H",
            " P1D",
            "P1D ",
            "P1D\n",
            "P 1D",
            "P\N{ARABIC-INDIC DIGIT ONE}D",
        )

    def test_error_is_value_error_naming_the_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "'P1Y'"):
            parse_duration("P1Y")

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 60, 1.5, b"PT1S"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_duration(value)  # type: ignore[arg-type]

    @unittest.skipUnless(
        getattr(sys, "get_int_max_str_digits", lambda: 0)(),
        "interpreter has no integer digit limit",
    )
    def test_component_beyond_digit_limit(self) -> None:
        digits = "1" * (sys.get_int_max_str_digits() + 1)
        with self.assertRaisesRegex(DurationParseError, "too many digits"):
            parse_duration(f"PT{digits}S")


if __name__ == "__main__":
    unittest.main()
