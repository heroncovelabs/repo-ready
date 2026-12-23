import unittest

from repo_ready.duration_human_formatter_a23p1 import (
    UNIT_SECONDS,
    format_duration,
    parse_duration,
)


class TestFormatDuration(unittest.TestCase):
    def test_zero_is_zero_seconds(self) -> None:
        self.assertEqual(format_duration(0), "0s")

    def test_full_example(self) -> None:
        self.assertEqual(format_duration(1 * 86400 + 2 * 3600 + 3 * 60 + 4), "1d 2h 3m 4s")

    def test_single_units(self) -> None:
        self.assertEqual(format_duration(1), "1s")
        self.assertEqual(format_duration(60), "1m")
        self.assertEqual(format_duration(3600), "1h")
        self.assertEqual(format_duration(86400), "1d")

    def test_zero_units_are_omitted(self) -> None:
        self.assertEqual(format_duration(86400 + 4), "1d 4s")
        self.assertEqual(format_duration(3600 + 60), "1h 1m")
        self.assertEqual(format_duration(2 * 86400 + 3600), "2d 1h")

    def test_boundaries_below_next_unit(self) -> None:
        self.assertEqual(format_duration(59), "59s")
        self.assertEqual(format_duration(61), "1m 1s")
        self.assertEqual(format_duration(3599), "59m 59s")
        self.assertEqual(format_duration(86399), "23h 59m 59s")

    def test_days_are_not_capped(self) -> None:
        self.assertEqual(format_duration(400 * 86400), "400d")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_rejects_non_int(self) -> None:
        for bad in (1.5, "60", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_duration(bad)  # type: ignore[arg-type]


class TestParseDuration(unittest.TestCase):
    def test_full_example(self) -> None:
        self.assertEqual(parse_duration("1d 2h 3m 4s"), 93784)

    def test_zero(self) -> None:
        self.assertEqual(parse_duration("0s"), 0)

    def test_single_units(self) -> None:
        self.assertEqual(parse_duration("45s"), 45)
        self.assertEqual(parse_duration("7m"), 420)
        self.assertEqual(parse_duration("3h"), 10800)
        self.assertEqual(parse_duration("2d"), 172800)

    def test_non_canonical_magnitudes_are_summed(self) -> None:
        self.assertEqual(parse_duration("90m"), 5400)
        self.assertEqual(parse_duration("1h 90m"), 9000)

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_duration("  1d   2h\t3m 4s "), 93784)

    def test_rejects_non_str(self) -> None:
        for bad in (60, None, b"1m"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_duration(bad)  # type: ignore[arg-type]

    def test_rejects_empty_or_blank(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)

    def test_rejects_malformed_tokens(self) -> None:
        for bad in ("5", "m", "1x", "1.5h", "-1m", "+2s", "1h2", "1 h", "1hm", "1M", "h1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)

    def test_rejects_repeated_unit(self) -> None:
        with self.assertRaises(ValueError):
            parse_duration("1m 2m")

    def test_rejects_out_of_order_units(self) -> None:
        for bad in ("1s 1m", "1m 1d", "2h 1d", "1s 1h"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)


class TestRoundTrip(unittest.TestCase):
    def test_round_trip_is_lossless(self) -> None:
        samples = [0, 1, 59, 60, 61, 3599, 3600, 86399, 86400, 93784, 10**7 + 13]
        for seconds in samples:
            with self.subTest(seconds=seconds):
                self.assertEqual(parse_duration(format_duration(seconds)), seconds)

    def test_format_of_parse_is_canonical(self) -> None:
        self.assertEqual(format_duration(parse_duration("1h 90m")), "2h 30m")

    def test_unit_table(self) -> None:
        self.assertEqual(UNIT_SECONDS, {"d": 86400, "h": 3600, "m": 60, "s": 1})


if __name__ == "__main__":
    unittest.main()
