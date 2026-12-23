import unittest

from repo_ready.rfc3339_timestamp_normalizer_n23p1 import normalize_rfc3339


class TestCase(unittest.TestCase):
    def assert_normalizes(self, cases: dict[str, str]) -> None:
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(normalize_rfc3339(value), expected)

    def assert_rejects(self, *values: str) -> None:
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_rfc3339(value)


class TestOffsets(TestCase):
    def test_utc_forms(self) -> None:
        expected = "2024-05-17T12:34:56Z"
        self.assert_normalizes(
            {
                "2024-05-17T12:34:56Z": expected,
                "2024-05-17t12:34:56z": expected,
                "2024-05-17T12:34:56+00:00": expected,
                "2024-05-17T12:34:56-00:00": expected,
            }
        )

    def test_positive_and_negative_offsets(self) -> None:
        self.assert_normalizes(
            {
                "2024-05-17T12:00:00+05:30": "2024-05-17T06:30:00Z",
                "2024-05-17T12:00:00-08:00": "2024-05-17T20:00:00Z",
                "2024-05-17T12:00:00+05:45": "2024-05-17T06:15:00Z",
                "2024-05-17T12:00:00+00:01": "2024-05-17T11:59:00Z",
                "2024-05-17T12:00:00+23:59": "2024-05-16T12:01:00Z",
                "2024-05-17T12:00:00-23:59": "2024-05-18T11:59:00Z",
            }
        )

    def test_rollover_across_month_year_and_leap_day(self) -> None:
        self.assert_normalizes(
            {
                "2024-01-01T00:30:00+01:00": "2023-12-31T23:30:00Z",
                "2023-12-31T23:30:00-01:00": "2024-01-01T00:30:00Z",
                "2024-03-01T01:00:00+02:00": "2024-02-29T23:00:00Z",
                "2023-03-01T01:00:00+02:00": "2023-02-28T23:00:00Z",
                "2000-02-28T23:00:00-02:00": "2000-02-29T01:00:00Z",
                "1900-02-28T23:00:00-02:00": "1900-03-01T01:00:00Z",
            }
        )

    def test_output_is_idempotent(self) -> None:
        once = normalize_rfc3339("2024-05-17T12:00:00.1200-03:30")
        self.assertEqual(normalize_rfc3339(once), once)


class TestFractions(TestCase):
    def test_trailing_zeros_are_dropped(self) -> None:
        self.assert_normalizes(
            {
                "2024-05-17T12:00:00.0Z": "2024-05-17T12:00:00Z",
                "2024-05-17T12:00:00.000000Z": "2024-05-17T12:00:00Z",
                "2024-05-17T12:00:00.500Z": "2024-05-17T12:00:00.5Z",
                "2024-05-17T12:00:00.0050Z": "2024-05-17T12:00:00.005Z",
            }
        )

    def test_precision_beyond_microseconds_is_exact(self) -> None:
        self.assert_normalizes(
            {
                "2024-05-17T12:00:00.123456789012+01:00": "2024-05-17T11:00:00.123456789012Z",
                "2024-12-31T23:59:59.9999999999Z": "2024-12-31T23:59:59.9999999999Z",
            }
        )


class TestLeapSeconds(TestCase):
    def test_leap_second_at_utc_month_end(self) -> None:
        self.assert_normalizes(
            {
                "2016-12-31T23:59:60Z": "2016-12-31T23:59:60Z",
                "2016-12-31T15:59:60-08:00": "2016-12-31T23:59:60Z",
                "2017-01-01T05:29:60.25+05:30": "2016-12-31T23:59:60.25Z",
                "2015-06-30T23:59:60Z": "2015-06-30T23:59:60Z",
            }
        )

    def test_misplaced_leap_second_is_rejected(self) -> None:
        self.assert_rejects(
            "2016-12-30T23:59:60Z",
            "2016-12-31T12:00:60Z",
            "2016-12-31T23:59:60+01:00",
            "2016-12-31T23:59:61Z",
        )


class TestRangeLimits(TestCase):
    def test_extreme_years(self) -> None:
        self.assert_normalizes(
            {
                "0001-01-01T00:00:00Z": "0001-01-01T00:00:00Z",
                "9999-12-31T23:59:59Z": "9999-12-31T23:59:59Z",
                "9999-12-31T23:59:60Z": "9999-12-31T23:59:60Z",
            }
        )

    def test_utc_result_outside_supported_years(self) -> None:
        self.assert_rejects(
            "0001-01-01T00:00:00+00:01",
            "9999-12-31T23:59:00-00:01",
            "0000-12-31T23:00:00-02:00",
        )


class TestInvalidInput(TestCase):
    def test_out_of_range_fields(self) -> None:
        self.assert_rejects(
            "2024-00-01T00:00:00Z",
            "2024-13-01T00:00:00Z",
            "2024-01-00T00:00:00Z",
            "2024-04-31T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2024-01-01T24:00:00Z",
            "2024-01-01T00:60:00Z",
            "2024-01-01T00:00:00+24:00",
            "2024-01-01T00:00:00+00:60",
        )

    def test_malformed_strings(self) -> None:
        self.assert_rejects(
            "",
            "2024-01-01",
            "2024-01-01T00:00:00",
            "2024-01-01T00:00Z",
            "2024-01-01 00:00:00Z",
            "2024-1-01T00:00:00Z",
            "20240101T000000Z",
            "2024-01-01T00:00:00.Z",
            "2024-01-01T00:00:00,5Z",
            "2024-01-01T00:00:00+0100",
            "2024-01-01T00:00:00+01",
            "2024-01-01T00:00:00Z+01:00",
            " 2024-01-01T00:00:00Z",
            "2024-01-01T00:00:00Z\n",
            "\uff12\uff10\uff12\uff14-01-01T00:00:00Z",
        )

    def test_non_strings_raise_type_error(self) -> None:
        for bad in (None, 0, b"2024-01-01T00:00:00Z"):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    normalize_rfc3339(bad)  # type: ignore[arg-type]

    def test_errors_do_not_echo_input(self) -> None:
        for bad in ("SECRET", "7777-77-01T00:00:00Z"):
            with self.assertRaises(ValueError) as ctx:
                normalize_rfc3339(bad)
            self.assertNotIn("SECRET", str(ctx.exception))
            self.assertNotIn("7777", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
