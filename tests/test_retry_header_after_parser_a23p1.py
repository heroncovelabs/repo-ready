import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retry_header_after_parser_a23p1 import RetryAfter, parse_retry_after

UTC = timezone.utc
# Sun, 06 Nov 1994 08:49:37 GMT
NOW = datetime(1994, 11, 6, 8, 49, 37, tzinfo=UTC)


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_delta_seconds(self) -> None:
        result = parse_retry_after("120", NOW)
        self.assertEqual(result.delay_seconds, 120)
        self.assertEqual(result.retry_at, NOW + timedelta(seconds=120))
        self.assertEqual(result.retry_at.tzinfo, UTC)

    def test_zero_delay(self) -> None:
        result = parse_retry_after("0", NOW)
        self.assertEqual(result, RetryAfter(retry_at=NOW, delay_seconds=0))

    def test_surrounding_spaces_and_tabs_are_trimmed(self) -> None:
        self.assertEqual(parse_retry_after(" \t30\t ", NOW).delay_seconds, 30)

    def test_leading_zeros_are_decimal(self) -> None:
        self.assertEqual(parse_retry_after("007", NOW).delay_seconds, 7)

    def test_large_delay_within_range(self) -> None:
        result = parse_retry_after("86400", NOW)
        self.assertEqual(result.retry_at, datetime(1994, 11, 7, 8, 49, 37, tzinfo=UTC))

    def test_out_of_range_delay_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("999999999999999999999999", NOW)
        with self.assertRaises(ValueError):
            parse_retry_after("9999999999999", NOW)


class TestHttpDate(unittest.TestCase):
    def test_imf_fixdate_future(self) -> None:
        result = parse_retry_after("Sun, 06 Nov 1994 08:49:46 GMT", NOW)
        self.assertEqual(result.delay_seconds, 9)
        self.assertEqual(result.retry_at, datetime(1994, 11, 6, 8, 49, 46, tzinfo=UTC))

    def test_imf_fixdate_in_past_gives_zero_delay(self) -> None:
        result = parse_retry_after("Sun, 06 Nov 1994 08:00:00 GMT", NOW)
        self.assertEqual(result.delay_seconds, 0)
        self.assertEqual(result.retry_at, datetime(1994, 11, 6, 8, 0, 0, tzinfo=UTC))

    def test_date_equal_to_now_gives_zero_delay(self) -> None:
        self.assertEqual(parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", NOW).delay_seconds, 0)

    def test_fractional_remaining_second_rounds_up(self) -> None:
        now = NOW.replace(microsecond=500000)
        result = parse_retry_after("Sun, 06 Nov 1994 08:49:38 GMT", now)
        self.assertEqual(result.delay_seconds, 1)

    def test_fractional_past_date_is_zero(self) -> None:
        now = NOW.replace(microsecond=500000)
        self.assertEqual(parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", now).delay_seconds, 0)

    def test_rfc850_form(self) -> None:
        result = parse_retry_after("Sunday, 06-Nov-94 08:49:57 GMT", NOW)
        self.assertEqual(result.delay_seconds, 20)
        self.assertEqual(result.retry_at, datetime(1994, 11, 6, 8, 49, 57, tzinfo=UTC))

    def test_rfc850_two_digit_year_expands_to_nearest_matching_year(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=UTC)
        result = parse_retry_after("Monday, 01-Jan-25 00:00:00 GMT", now)
        self.assertEqual(result.retry_at.year, 2025)

    def test_rfc850_year_fifty_years_ahead_stays_in_current_century(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=UTC)
        result = parse_retry_after("Friday, 01-Jan-74 00:00:00 GMT", now)
        self.assertEqual(result.retry_at.year, 2074)

    def test_rfc850_year_beyond_fifty_years_goes_to_previous_century(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=UTC)
        result = parse_retry_after("Friday, 01-Jan-75 00:00:00 GMT", now)
        self.assertEqual(result.retry_at.year, 1975)
        self.assertEqual(result.delay_seconds, 0)

    def test_rfc850_old_year_in_past(self) -> None:
        now = datetime(2024, 1, 1, tzinfo=UTC)
        result = parse_retry_after("Friday, 01-Jan-99 00:00:00 GMT", now)
        self.assertEqual(result.retry_at.year, 1999)

    def test_asctime_form(self) -> None:
        result = parse_retry_after("Sun Nov  6 08:49:46 1994", NOW)
        self.assertEqual(result.delay_seconds, 9)

    def test_asctime_two_digit_day(self) -> None:
        result = parse_retry_after("Sun Nov 16 08:49:37 1994", NOW)
        self.assertEqual(result.delay_seconds, 10 * 86400)

    def test_leap_day_is_accepted(self) -> None:
        now = datetime(2024, 2, 1, tzinfo=UTC)
        result = parse_retry_after("Thu, 29 Feb 2024 00:00:00 GMT", now)
        self.assertEqual(result.delay_seconds, 28 * 86400)

    def test_surrounding_whitespace_around_date(self) -> None:
        result = parse_retry_after("  Sun, 06 Nov 1994 08:49:46 GMT\t", NOW)
        self.assertEqual(result.delay_seconds, 9)

    def test_all_three_forms_agree_on_same_instant(self) -> None:
        values = (
            "Sun, 06 Nov 1994 09:00:00 GMT",
            "Sunday, 06-Nov-94 09:00:00 GMT",
            "Sun Nov  6 09:00:00 1994",
        )
        results = {parse_retry_after(value, NOW).retry_at for value in values}
        self.assertEqual(results, {datetime(1994, 11, 6, 9, 0, 0, tzinfo=UTC)})


class TestClock(unittest.TestCase):
    def test_non_utc_clock_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        now = datetime(1994, 11, 6, 10, 49, 37, tzinfo=plus_two)
        result = parse_retry_after("120", now)
        self.assertEqual(result.retry_at, NOW + timedelta(seconds=120))
        self.assertEqual(result.retry_at.utcoffset(), timedelta(0))

    def test_same_header_different_clock_gives_different_delay(self) -> None:
        later = NOW + timedelta(seconds=40)
        self.assertEqual(parse_retry_after("Sun, 06 Nov 1994 08:49:46 GMT", later).delay_seconds, 0)

    def test_naive_clock_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("5", datetime(1994, 11, 6, 8, 49, 37))

    def test_non_datetime_clock_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_retry_after("5", 0)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        result = parse_retry_after("5", NOW)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.delay_seconds = 6  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_non_string_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_retry_after(120, NOW)  # type: ignore[arg-type]

    def test_empty_values_are_rejected(self) -> None:
        for value in ("", "   ", "\t"):
            with self.assertRaises(ValueError):
                parse_retry_after(value, NOW)

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "+5", "1.5", "1e3", "1 2", "12s", "0x1A", "\u0661\u0662"):
            with self.assertRaises(ValueError, msg=value):
                parse_retry_after(value, NOW)

    def test_unknown_day_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("Xyz, 06 Nov 1994 08:49:37 GMT", NOW)
        with self.assertRaises(ValueError):
            parse_retry_after("Funday, 06-Nov-94 08:49:37 GMT", NOW)

    def test_unknown_month_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("Sun, 06 Nod 1994 08:49:37 GMT", NOW)
        with self.assertRaises(ValueError):
            parse_retry_after("Sun Foo  6 08:49:37 1994", NOW)

    def test_impossible_dates_are_rejected(self) -> None:
        for value in (
            "Mon, 30 Feb 2024 00:00:00 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 06 Nov 1994 08:60:00 GMT",
            "Sun, 06 Nov 1994 08:49:60 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
            "Thu, 29 Feb 2023 00:00:00 GMT",
        ):
            with self.assertRaises(ValueError, msg=value):
                parse_retry_after(value, NOW)

    def test_wrong_zone_or_shape_is_rejected(self) -> None:
        for value in (
            "Sun, 06 Nov 1994 08:49:37 PST",
            "Sun, 06 Nov 1994 08:49 GMT",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "sun, 06 nov 1994 08:49:37 gmt",
            "Sun, 06 Nov 1994 08:49:37 GMT extra",
        ):
            with self.assertRaises(ValueError, msg=value):
                parse_retry_after(value, NOW)

    def test_error_message_names_the_header(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_retry_after("garbage", NOW)
        self.assertIn("Retry-After", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
