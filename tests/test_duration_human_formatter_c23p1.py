import unittest

from repo_ready.duration_human_formatter_c23p1 import format_duration, parse_duration


class TestFormatDuration(unittest.TestCase):
    def test_zero_is_zero_seconds(self) -> None:
        self.assertEqual(format_duration(0), "0s")

    def test_single_units(self) -> None:
        self.assertEqual(format_duration(1), "1s")
        self.assertEqual(format_duration(59), "59s")
        self.assertEqual(format_duration(60), "1m")
        self.assertEqual(format_duration(3600), "1h")
        self.assertEqual(format_duration(86400), "1d")

    def test_mixed_units_in_order(self) -> None:
        self.assertEqual(format_duration(93784), "1d 2h 3m 4s")
        self.assertEqual(format_duration(3723), "1h 2m 3s")

    def test_zero_units_are_omitted(self) -> None:
        self.assertEqual(format_duration(86400 + 4), "1d 4s")
        self.assertEqual(format_duration(2 * 3600 + 5), "2h 5s")
        self.assertEqual(format_duration(86400 + 3600), "1d 1h")

    def test_days_are_not_split(self) -> None:
        self.assertEqual(format_duration(604800), "7d")
        self.assertEqual(format_duration(365 * 86400), "365d")

    def test_boundaries_between_units(self) -> None:
        self.assertEqual(format_duration(3599), "59m 59s")
        self.assertEqual(format_duration(86399), "23h 59m 59s")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_rejects_non_int(self) -> None:
        for bad in (1.5, "60", None, True, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_duration(bad)  # type: ignore[arg-type]


class TestParseDuration(unittest.TestCase):
    def test_parses_canonical_form(self) -> None:
        self.assertEqual(parse_duration("1d 2h 3m 4s"), 93784)
        self.assertEqual(parse_duration("0s"), 0)
        self.assertEqual(parse_duration("7d"), 604800)

    def test_tolerates_extra_whitespace(self) -> None:
        self.assertEqual(parse_duration("  1h   2m\t3s  "), 3723)

    def test_units_may_be_omitted(self) -> None:
        self.assertEqual(parse_duration("2m"), 120)
        self.assertEqual(parse_duration("1d 30s"), 86430)

    def test_round_trip_is_lossless(self) -> None:
        samples = [0, 1, 59, 60, 61, 3599, 3600, 86399, 86400, 93784, 604800, 10**9 + 7]
        for n in samples:
            with self.subTest(n=n):
                self.assertEqual(parse_duration(format_duration(n)), n)
        for n in range(0, 5000):
            self.assertEqual(parse_duration(format_duration(n)), n)

    def test_rejects_empty_and_blank(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)

    def test_rejects_malformed_tokens(self) -> None:
        for bad in ("5", "h", "1x", "1.5h", "-1s", "1h,2m", "1 hour", "1d2", "+3s"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)

    def test_rejects_out_of_order_or_repeated_units(self) -> None:
        for bad in ("1s 1m", "1h 1d", "1m 1m", "2h 1h", "1s 2s"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (60, None, b"1m"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_duration(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
