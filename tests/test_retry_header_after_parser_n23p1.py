import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retry_header_after_parser_n23p1 import parse_retry_after

UTC = timezone.utc
NOW = datetime(1994, 11, 6, 8, 0, 0, tzinfo=UTC)
IMF = "Sun, 06 Nov 1994 08:49:37 GMT"  # 49m37s after NOW


class TestDeltaSeconds(unittest.TestCase):
    def test_plain_seconds(self) -> None:
        self.assertEqual(parse_retry_after("120", NOW), timedelta(seconds=120))

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_retry_after("0", NOW), timedelta(0))

    def test_leading_zeros_and_surrounding_whitespace(self) -> None:
        self.assertEqual(parse_retry_after("  007\t", NOW), timedelta(seconds=7))

    def test_large_value(self) -> None:
        self.assertEqual(
            parse_retry_after("86400", NOW), timedelta(days=1)
        )

    def test_delta_ignores_clock(self) -> None:
        later = datetime(2030, 1, 1, tzinfo=UTC)
        self.assertEqual(parse_retry_after("5", later), timedelta(seconds=5))

    def test_malformed_delta_values(self) -> None:
        for value in ("-1", "+5", "1.5", "1e3", "12s", "1 2", "0x10"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_retry_after(value, NOW)


class TestHttpDate(unittest.TestCase):
    def test_future_date_gives_remaining_delay(self) -> None:
        self.assertEqual(
            parse_retry_after(IMF, NOW), timedelta(minutes=49, seconds=37)
        )

    def test_date_equal_to_now_gives_zero(self) -> None:
        self.assertEqual(
            parse_retry_after("Sun, 06 Nov 1994 08:00:00 GMT", NOW), timedelta(0)
        )

    def test_past_date_is_clamped_to_zero(self) -> None:
        self.assertEqual(
            parse_retry_after("Sun, 06 Nov 1994 07:59:59 GMT", NOW), timedelta(0)
        )

    def test_whitespace_around_date(self) -> None:
        self.assertEqual(
            parse_retry_after(f" {IMF}\t", NOW), timedelta(minutes=49, seconds=37)
        )

    def test_every_month_name_is_understood(self) -> None:
        months = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        for number, name in enumerate(months, start=1):
            value = f"Mon, 01 {name} 2000 00:00:00 GMT"
            with self.subTest(month=name):
                clock = datetime(2000, number, 1, tzinfo=UTC) - timedelta(hours=1)
                self.assertEqual(parse_retry_after(value, clock), timedelta(hours=1))

    def test_leap_day_is_accepted(self) -> None:
        clock = datetime(2024, 2, 28, tzinfo=UTC)
        self.assertEqual(
            parse_retry_after("Thu, 29 Feb 2024 00:00:00 GMT", clock),
            timedelta(days=1),
        )

    def test_invalid_calendar_dates_are_rejected(self) -> None:
        for value in (
            "Thu, 30 Feb 2023 00:00:00 GMT",
            "Thu, 00 Jan 2023 00:00:00 GMT",
            "Tue, 01 Jan 2023 24:00:00 GMT",
            "Tue, 01 Jan 2023 00:60:00 GMT",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_retry_after(value, NOW)

    def test_unknown_names_are_rejected(self) -> None:
        for value in (
            "Xyz, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 Foo 1994 08:49:37 GMT",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_retry_after(value, NOW)

    def test_other_http_date_forms_are_rejected(self) -> None:
        for value in (
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun Nov  6 08:49:37 1994",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 08:49:37",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_retry_after(value, NOW)


class TestClock(unittest.TestCase):
    def test_non_utc_aware_clock_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        clock = datetime(1994, 11, 6, 10, 0, 0, tzinfo=plus_two)  # == 08:00 UTC
        self.assertEqual(
            parse_retry_after(IMF, clock), timedelta(minutes=49, seconds=37)
        )

    def test_naive_clock_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_retry_after("10", datetime(2024, 1, 1))

    def test_non_datetime_clock_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_retry_after("10", 1700000000)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_retry_after(IMF, NOW), parse_retry_after(IMF, NOW))


class TestInvalidInput(unittest.TestCase):
    def test_empty_and_blank_values(self) -> None:
        for value in ("", " ", "\t \t"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    parse_retry_after(value, NOW)

    def test_non_string_value(self) -> None:
        for value in (None, 120, b"120"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(TypeError):
                    parse_retry_after(value, NOW)  # type: ignore[arg-type]

    def test_error_message_does_not_echo_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_retry_after("token=secret42", NOW)
        self.assertNotIn("secret42", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
