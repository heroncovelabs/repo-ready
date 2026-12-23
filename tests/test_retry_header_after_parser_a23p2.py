import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retry_header_after_parser_a23p2 import (
    RetryAfter,
    RetryAfterError,
    parse_http_date,
    parse_retry_after,
    retry_after_seconds,
)

NOW = datetime(1994, 11, 6, 8, 49, 0, tzinfo=timezone.utc)
TARGET = datetime(1994, 11, 6, 8, 49, 37, tzinfo=timezone.utc)


class TestDelaySeconds(unittest.TestCase):
    def test_plain_delay(self) -> None:
        result = parse_retry_after("120", NOW)
        self.assertEqual(
            result,
            RetryAfter(kind="delay", delay_seconds=120, retry_at=NOW + timedelta(seconds=120)),
        )

    def test_zero_delay(self) -> None:
        result = parse_retry_after("0", NOW)
        self.assertEqual(result.delay_seconds, 0)
        self.assertEqual(result.retry_at, NOW)

    def test_leading_zeros_are_allowed(self) -> None:
        self.assertEqual(retry_after_seconds("007", NOW), 7)

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(retry_after_seconds(" \t30\t ", NOW), 30)

    def test_large_delay_within_range(self) -> None:
        self.assertEqual(retry_after_seconds("86400000", NOW), 86400000)

    def test_delay_too_large_for_datetime(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after("9" * 30, NOW)

    def test_retry_at_keeps_sub_second_clock(self) -> None:
        now = NOW.replace(microsecond=250000)
        self.assertEqual(parse_retry_after("1", now).retry_at, now + timedelta(seconds=1))


class TestHttpDateForms(unittest.TestCase):
    def test_imf_fixdate(self) -> None:
        result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", NOW)
        self.assertEqual(result, RetryAfter(kind="date", delay_seconds=37, retry_at=TARGET))

    def test_rfc850_date(self) -> None:
        result = parse_retry_after("Sunday, 06-Nov-94 08:49:37 GMT", NOW)
        self.assertEqual(result, RetryAfter(kind="date", delay_seconds=37, retry_at=TARGET))

    def test_asctime_date_with_padded_day(self) -> None:
        result = parse_retry_after("Sun Nov  6 08:49:37 1994", NOW)
        self.assertEqual(result, RetryAfter(kind="date", delay_seconds=37, retry_at=TARGET))

    def test_asctime_date_with_two_digit_day(self) -> None:
        now = datetime(2026, 12, 23, tzinfo=timezone.utc)
        self.assertEqual(
            parse_http_date("Thu Dec 24 00:00:00 2026", now),
            datetime(2026, 12, 24, tzinfo=timezone.utc),
        )

    def test_whitespace_around_date_is_ignored(self) -> None:
        self.assertEqual(retry_after_seconds("  Sun, 06 Nov 1994 08:49:37 GMT\t", NOW), 37)

    def test_result_is_utc_aware(self) -> None:
        parsed = parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT", NOW)
        self.assertEqual(parsed.tzinfo, timezone.utc)

    def test_leap_day(self) -> None:
        now = datetime(2024, 2, 28, 23, 59, 59, tzinfo=timezone.utc)
        self.assertEqual(retry_after_seconds("Thu, 29 Feb 2024 00:00:00 GMT", now), 1)

    def test_crossing_year_boundary(self) -> None:
        now = datetime(2026, 12, 31, 23, 59, 0, tzinfo=timezone.utc)
        self.assertEqual(retry_after_seconds("Fri, 01 Jan 2027 00:01:00 GMT", now), 120)


class TestDateRelativeToClock(unittest.TestCase):
    def test_past_date_clamps_to_zero(self) -> None:
        now = TARGET + timedelta(hours=1)
        result = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", now)
        self.assertEqual(result.delay_seconds, 0)
        self.assertEqual(result.retry_at, TARGET)

    def test_date_equal_to_now_is_zero(self) -> None:
        self.assertEqual(retry_after_seconds("Sun, 06 Nov 1994 08:49:37 GMT", TARGET), 0)

    def test_sub_second_remainder_rounds_up(self) -> None:
        now = NOW.replace(microsecond=1)
        self.assertEqual(retry_after_seconds("Sun, 06 Nov 1994 08:49:37 GMT", now), 37)
        now = TARGET - timedelta(microseconds=1)
        self.assertEqual(retry_after_seconds("Sun, 06 Nov 1994 08:49:37 GMT", now), 1)

    def test_output_is_deterministic(self) -> None:
        header = "Sun, 06 Nov 1994 08:49:37 GMT"
        results = {parse_retry_after(header, NOW) for _ in range(5)}
        self.assertEqual(len(results), 1)


class TestRfc850TwoDigitYears(unittest.TestCase):
    def test_year_in_current_century(self) -> None:
        now = datetime(2026, 12, 23, tzinfo=timezone.utc)
        self.assertEqual(
            parse_http_date("Thursday, 24-Dec-26 00:00:00 GMT", now),
            datetime(2026, 12, 24, tzinfo=timezone.utc),
        )

    def test_year_exactly_fifty_years_ahead_stays_in_future(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(parse_http_date("Wednesday, 01-Jan-76 00:00:00 GMT", now).year, 2076)

    def test_year_more_than_fifty_years_ahead_moves_to_past_century(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(parse_http_date("Saturday, 01-Jan-77 00:00:00 GMT", now).year, 1977)


class TestInvalidValues(unittest.TestCase):
    def assert_invalid(self, value: str) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after(value, NOW)

    def test_empty_and_blank(self) -> None:
        for value in ("", "   ", "\t"):
            with self.subTest(value=value):
                self.assert_invalid(value)

    def test_malformed_delays(self) -> None:
        for value in ("-1", "+5", "1.5", "1e3", "12abc", "1 2", "٣"):
            with self.subTest(value=value):
                self.assert_invalid(value)

    def test_malformed_dates(self) -> None:
        for value in (
            "soon",
            "Sun, 06 Nov 1994 08:49:37",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "Sun 06 Nov 1994 08:49:37 GMT",
            "Sun,  06 Nov 1994 08:49:37 GMT",
            "1994-11-06T08:49:37Z",
            "Sun, 06 Nov 94 08:49:37 GMT",
            "Sunday, 06-Nov-1994 08:49:37 GMT",
            "Sun Nov 6 08:49:37 1994",
        ):
            with self.subTest(value=value):
                self.assert_invalid(value)

    def test_unknown_names_and_case(self) -> None:
        for value in (
            "sun, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 NOV 1994 08:49:37 GMT",
            "Xyz, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 Foo 1994 08:49:37 GMT",
            "Sun, 06-Nov-94 08:49:37 GMT",
            "Sunday, 06 Nov 1994 08:49:37 GMT",
        ):
            with self.subTest(value=value):
                self.assert_invalid(value)

    def test_weekday_mismatch(self) -> None:
        self.assert_invalid("Mon, 06 Nov 1994 08:49:37 GMT")
        self.assert_invalid("Monday, 06-Nov-94 08:49:37 GMT")
        self.assert_invalid("Mon Nov  6 08:49:37 1994")

    def test_out_of_range_calendar_fields(self) -> None:
        for value in (
            "Thu, 31 Feb 1994 08:49:37 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 06 Nov 1994 08:60:00 GMT",
            "Sun, 06 Nov 1994 08:49:60 GMT",
            "Sat, 01 Jan 0000 00:00:00 GMT",
        ):
            with self.subTest(value=value):
                self.assert_invalid(value)

    def test_non_string_value(self) -> None:
        for value in (120, None, b"120"):
            with self.subTest(value=value):
                with self.assertRaises(RetryAfterError):
                    parse_retry_after(value, NOW)  # type: ignore[arg-type]
        with self.assertRaises(RetryAfterError):
            parse_http_date(None, NOW)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("bogus", NOW)


class TestInvalidClock(unittest.TestCase):
    def test_naive_clock_rejected(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after("10", datetime(2026, 12, 23))

    def test_non_utc_clock_rejected(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        with self.assertRaises(RetryAfterError):
            parse_retry_after("10", datetime(2026, 12, 23, tzinfo=plus_two))
        with self.assertRaises(RetryAfterError):
            parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT", datetime(2026, 12, 23, tzinfo=plus_two))

    def test_non_datetime_clock_rejected(self) -> None:
        for now in (None, 0, "2026-12-23T00:00:00Z"):
            with self.subTest(now=now):
                with self.assertRaises(RetryAfterError):
                    parse_retry_after("10", now)  # type: ignore[arg-type]

    def test_zero_offset_timezone_is_accepted(self) -> None:
        zero = timezone(timedelta(0), "Z")
        now = datetime(1994, 11, 6, 8, 49, 0, tzinfo=zero)
        result = parse_retry_after("5", now)
        self.assertEqual(result.retry_at, NOW + timedelta(seconds=5))
        self.assertEqual(result.retry_at.tzinfo, timezone.utc)


if __name__ == "__main__":
    unittest.main()
