import unittest

from repo_ready.iso8601_duration_parser_a23p1_d23m2_065 import (
    DurationError,
    parse_duration_seconds,
)


class TestParse(unittest.TestCase):
    def test_valid(self) -> None:
        cases = {
            "PT0S": 0,
            "P0D": 0,
            "PT1S": 1,
            "PT1M": 60,
            "PT1H": 3600,
            "P1D": 86400,
            "P1DT2H3M4S": 86400 + 7200 + 180 + 4,
            "PT90M": 5400,
            "PT100S": 100,
            "P2DT30S": 172830,
            "PT007S": 7,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_duration_seconds(text), expected)

    def test_large_exact(self) -> None:
        self.assertEqual(parse_duration_seconds("P99999999999D"), 99999999999 * 86400)

    def test_invalid(self) -> None:
        bad = [
            "", "P", "PT", "P1DT", "1D", "pt1s", "PT1s", " PT1S", "PT1S ",
            "P1Y", "P1M", "P1W", "P1Y2M", "PT1.5S", "PT1,5S", "PT-1S",
            "-PT1S", "+PT1S", "P-1D", "PT1S1M", "PT1M1H", "P1DT1D", "PT1",
            "P1", "P1H", "PTS", "PT1H1H", "P1D1D", "PT\u0663S", "PT1S\n",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(DurationError):
                    parse_duration_seconds(text)

    def test_non_string(self) -> None:
        for value in (None, 5, b"PT1S"):
            with self.subTest(value=value):
                with self.assertRaises(DurationError):
                    parse_duration_seconds(value)  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(DurationError, ValueError))


if __name__ == "__main__":
    unittest.main()
