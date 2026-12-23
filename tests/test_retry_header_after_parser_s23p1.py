import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retry_header_after_parser_s23p1 import (
    DELTA_SECONDS,
    HTTP_DATE,
    RetryAfter,
    parse_retry_after,
)


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=timezone.utc)


NOW = utc(2026, 12, 23, 12, 0, 0)
BEFORE_EXAMPLE = utc(1994, 11, 6, 8, 49, 0)
EXAMPLE = utc(1994, 11, 6, 8, 49, 37)


class TestDeltaSeconds(unittest.TestCase):
    def test_delay_and_retry_time(self) -> None:
        self.assertEqual(
            parse_retry_after("120", NOW),
            RetryAfter(DELTA_SECONDS, 120, utc(2026, 12, 23, 12, 2, 0)),
        )

    def test_zero_leading_zeros_and_whitespace(self) -> None:
        self.assertEqual(parse_retry_after("0", NOW).retry_at, NOW)
        self.assertEqual(parse_retry_after(" \t007\t ", NOW).delay_seconds, 7)
        self.assertEqual(parse_retry_after("0" * 5000 + "5", NOW).delay_seconds, 5)
        self.assertEqual(parse_retry_after("000", NOW).delay_seconds, 0)

    def test_out_of_range(self) -> None:
        for value in ("999999999999", "9" * 20, "9" * 5000):
            with self.assertRaisesRegex(ValueError, "out of range"):
                parse_retry_after(value, NOW)


class TestHttpDate(unittest.TestCase):
    def test_all_three_formats(self) -> None:
        for value in (
            "Sun, 06 Nov 1994 08:49:37 GMT",
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun Nov  6 08:49:37 1994",
        ):
            with self.subTest(value=value):
                self.assertEqual(
                    parse_retry_after(value, BEFORE_EXAMPLE),
                    RetryAfter(HTTP_DATE, 37, EXAMPLE),
                )

    def test_asctime_two_digit_day(self) -> None:
        result = parse_retry_after("Wed Nov 16 08:49:37 1994", BEFORE_EXAMPLE)
        self.assertEqual(result.retry_at, utc(1994, 11, 16, 8, 49, 37))

    def test_past_and_present_dates_have_zero_delay(self) -> None:
        for now in (EXAMPLE, NOW):
            result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", now)
            self.assertEqual(result.delay_seconds, 0)
            self.assertEqual(result.retry_at, EXAMPLE)

    def test_fractional_delay_rounds_up(self) -> None:
        value = "Sun, 06 Nov 1994 08:49:37 GMT"
        early = EXAMPLE - timedelta(microseconds=1)
        self.assertEqual(parse_retry_after(value, early).delay_seconds, 1)
        later = EXAMPLE + timedelta(microseconds=1)
        self.assertEqual(parse_retry_after(value, later).delay_seconds, 0)

    def test_two_digit_year_fifty_year_window(self) -> None:
        at_limit = parse_retry_after("Wednesday, 23-Dec-76 12:00:00 GMT", NOW)
        self.assertEqual(at_limit.retry_at, utc(2076, 12, 23, 12, 0, 0))
        beyond = parse_retry_after("Thursday, 23-Dec-76 12:00:01 GMT", NOW)
        self.assertEqual(beyond.retry_at, utc(1976, 12, 23, 12, 0, 1))
        self.assertEqual(beyond.delay_seconds, 0)

    def test_two_digit_year_in_next_century(self) -> None:
        result = parse_retry_after(
            "Friday, 01-Jan-00 00:00:00 GMT", utc(2099, 12, 31, 23, 59, 0)
        )
        self.assertEqual(result.retry_at, utc(2100, 1, 1))
        self.assertEqual(result.delay_seconds, 60)

    def test_leap_second_and_leap_day(self) -> None:
        leap_second = parse_retry_after(
            "Sat, 31 Dec 2016 23:59:60 GMT", utc(2016, 12, 31, 23, 59, 59)
        )
        self.assertEqual(leap_second.retry_at, utc(2017, 1, 1))
        self.assertEqual(leap_second.delay_seconds, 1)
        leap_day = parse_retry_after("Thu, 29 Feb 2024 00:00:00 GMT", NOW)
        self.assertEqual(leap_day.retry_at, utc(2024, 2, 29))


class TestInvalidInput(unittest.TestCase):
    def test_unrecognised_values(self) -> None:
        for value in (
            "",
            "   ",
            "-1",
            "+1",
            "1.5",
            "1_000",
            "12 0",
            "\N{ARABIC-INDIC DIGIT ONE}",
            "120\n",
            "soon",
            "sun, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 06 Nov 1994 08:49:37 +0000",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "Sun Nov 6 08:49:37 1994",
            "1994-11-06T08:49:37Z",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "neither"):
                    parse_retry_after(value, NOW)

    def test_impossible_dates(self) -> None:
        for value in (
            "Wed, 29 Feb 2023 00:00:00 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 06 Nov 1994 08:60:00 GMT",
            "Sun, 06 Nov 1994 08:49:61 GMT",
            "Sat, 01 Jan 0000 00:00:00 GMT",
            "Fri, 31 Dec 9999 23:59:60 GMT",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "out of range"):
                    parse_retry_after(value, NOW)

    def test_wrong_day_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "day name"):
            parse_retry_after("Mon, 06 Nov 1994 08:49:37 GMT", NOW)

    def test_non_string_value(self) -> None:
        for value in (None, 120, b"120"):
            with self.assertRaises(TypeError):
                parse_retry_after(value, NOW)  # type: ignore[arg-type]

    def test_non_datetime_clock(self) -> None:
        with self.assertRaises(TypeError):
            parse_retry_after("1", 0)  # type: ignore[arg-type]

    def test_naive_or_non_utc_clock(self) -> None:
        offset = timezone(timedelta(hours=1))
        for now in (datetime(2026, 1, 1), datetime(2026, 1, 1, tzinfo=offset)):
            with self.assertRaisesRegex(ValueError, "UTC"):
                parse_retry_after("1", now)


class TestResult(unittest.TestCase):
    def test_zero_offset_clock_is_normalised_to_utc(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone(timedelta(0), "Zulu"))
        self.assertIs(parse_retry_after("1", now).retry_at.tzinfo, timezone.utc)

    def test_result_is_frozen_and_deterministic(self) -> None:
        result = parse_retry_after("5", NOW)
        self.assertEqual(result, parse_retry_after("5", NOW))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.delay_seconds = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
