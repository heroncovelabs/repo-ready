import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser_c23p1 import (
    LogRecord,
    parse_clf_line,
    parse_clf_lines,
)

GIF_LINE = (
    '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] '
    '"GET /apache_pb.gif HTTP/1.0" 200 2326'
)
UTC_MINUS_7 = timezone(timedelta(hours=-7))


class TestDataclass(unittest.TestCase):
    def test_record_is_frozen(self) -> None:
        record = parse_clf_line(GIF_LINE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.status = 500  # type: ignore[misc]


class TestParseClfLineHappyPath(unittest.TestCase):
    def test_all_fields(self) -> None:
        record = parse_clf_line(GIF_LINE)
        self.assertEqual(
            record,
            LogRecord(
                host="127.0.0.1",
                timestamp=datetime(2000, 10, 10, 13, 55, 36, tzinfo=UTC_MINUS_7),
                method="GET",
                path="/apache_pb.gif",
                status=200,
                size=2326,
            ),
        )

    def test_timestamp_is_timezone_aware(self) -> None:
        record = parse_clf_line(GIF_LINE)
        self.assertIsNotNone(record.timestamp.tzinfo)
        self.assertEqual(record.timestamp.utcoffset(), timedelta(hours=-7))

    def test_positive_offset_with_minutes(self) -> None:
        line = '10.0.0.1 - - [01/Jan/2024:00:00:00 +0530] "HEAD / HTTP/1.1" 204 0'
        record = parse_clf_line(line)
        self.assertEqual(record.timestamp.utcoffset(), timedelta(hours=5, minutes=30))
        self.assertEqual(record.timestamp.year, 2024)
        self.assertEqual(record.timestamp.month, 1)
        self.assertEqual(record.size, 0)

    def test_dash_size_becomes_none(self) -> None:
        line = 'host.example - - [05/Mar/2021:08:09:10 +0000] "GET /x HTTP/1.1" 304 -'
        record = parse_clf_line(line)
        self.assertIsNone(record.size)
        self.assertEqual(record.status, 304)

    def test_request_without_protocol(self) -> None:
        line = 'h - - [05/Mar/2021:08:09:10 +0000] "POST /submit" 201 12'
        record = parse_clf_line(line)
        self.assertEqual((record.method, record.path), ("POST", "/submit"))

    def test_path_with_query_string_is_kept(self) -> None:
        line = 'h - - [05/Mar/2021:08:09:10 +0000] "GET /search?q=a+b&n=2 HTTP/1.1" 200 99'
        self.assertEqual(parse_clf_line(line).path, "/search?q=a+b&n=2")

    def test_ipv6_host(self) -> None:
        line = '2001:db8::1 - - [05/Mar/2021:08:09:10 +0000] "GET / HTTP/2.0" 200 5'
        self.assertEqual(parse_clf_line(line).host, "2001:db8::1")

    def test_trailing_newline_is_tolerated(self) -> None:
        self.assertEqual(parse_clf_line(GIF_LINE + "\r\n"), parse_clf_line(GIF_LINE))

    def test_every_month_abbreviation(self) -> None:
        months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
        for number, name in enumerate(months, start=1):
            line = f'h - - [15/{name}/2020:12:00:00 +0000] "GET / HTTP/1.1" 200 1'
            with self.subTest(month=name):
                self.assertEqual(parse_clf_line(line).timestamp.month, number)

    def test_status_boundaries(self) -> None:
        for status in ("100", "599"):
            line = f'h - - [15/Jun/2020:12:00:00 +0000] "GET / HTTP/1.1" {status} 1'
            with self.subTest(status=status):
                self.assertEqual(parse_clf_line(line).status, int(status))

    def test_leap_day_is_valid(self) -> None:
        line = 'h - - [29/Feb/2024:23:59:59 +0000] "GET / HTTP/1.1" 200 1'
        self.assertEqual(parse_clf_line(line).timestamp.day, 29)

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_clf_line(GIF_LINE), parse_clf_line(GIF_LINE))


class TestParseClfLineErrors(unittest.TestCase):
    def assertInvalid(self, line: str) -> None:
        with self.assertRaises(ValueError):
            parse_clf_line(line)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_line(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_clf_line(GIF_LINE.encode())  # type: ignore[arg-type]

    def test_empty_line(self) -> None:
        self.assertInvalid("")

    def test_missing_fields(self) -> None:
        self.assertInvalid('127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.0"')
        self.assertInvalid("127.0.0.1 - frank 200 2326")

    def test_extra_trailing_text(self) -> None:
        self.assertInvalid(GIF_LINE + " extra")

    def test_leading_whitespace(self) -> None:
        self.assertInvalid(" " + GIF_LINE)

    def test_unterminated_request_quote(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.0 200 1')

    def test_dash_request_is_rejected(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "-" 400 0')

    def test_request_with_too_many_parts(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / a b HTTP/1.1" 200 1')

    def test_request_with_empty_path(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET  HTTP/1.1" 200 1')

    def test_invalid_method(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "G3T / HTTP/1.1" 200 1')

    def test_status_must_be_three_digits(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 20 1')
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 2000 1')

    def test_status_out_of_range(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 099 1')
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 600 1')

    def test_negative_size_is_rejected(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 200 -1')

    def test_non_numeric_size(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.1" 200 12k')

    def test_unknown_month(self) -> None:
        self.assertInvalid('h - - [10/Foo/2000:13:55:36 -0700] "GET / HTTP/1.1" 200 1')

    def test_malformed_timestamp(self) -> None:
        self.assertInvalid('h - - [2000-10-10 13:55:36] "GET / HTTP/1.1" 200 1')
        self.assertInvalid('h - - [10/Oct/2000:13:55:36] "GET / HTTP/1.1" 200 1')

    def test_out_of_range_timestamp(self) -> None:
        self.assertInvalid('h - - [31/Feb/2000:13:55:36 +0000] "GET / HTTP/1.1" 200 1')
        self.assertInvalid('h - - [10/Oct/2000:25:55:36 +0000] "GET / HTTP/1.1" 200 1')

    def test_invalid_utc_offset_minutes(self) -> None:
        self.assertInvalid('h - - [10/Oct/2000:13:55:36 +0075] "GET / HTTP/1.1" 200 1')

    def test_error_message_does_not_echo_line(self) -> None:
        secret = "token=hunter2"
        line = f'h - - [10/Oct/2000:13:55:36 -0700] "GET /?{secret} HTTP/1.1" 999 1'
        with self.assertRaises(ValueError) as ctx:
            parse_clf_line(line)
        self.assertNotIn(secret, str(ctx.exception))


class TestParseClfLines(unittest.TestCase):
    def test_parses_in_order_and_skips_blank_lines(self) -> None:
        second = 'other - - [10/Oct/2000:13:56:00 -0700] "POST /a HTTP/1.1" 500 -'
        records = parse_clf_lines([GIF_LINE, "", "   \t", second])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].path, "/apache_pb.gif")
        self.assertEqual(records[1].host, "other")
        self.assertEqual(records[1].status, 500)

    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(parse_clf_lines([]), [])
        self.assertEqual(parse_clf_lines(iter(())), [])

    def test_returns_a_list(self) -> None:
        self.assertIsInstance(parse_clf_lines([GIF_LINE]), list)

    def test_generator_input(self) -> None:
        records = parse_clf_lines(line for line in [GIF_LINE, GIF_LINE])
        self.assertEqual(len(records), 2)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_clf_lines([GIF_LINE, "", "not a log line"])
        self.assertIn("line 3", str(ctx.exception))

    def test_error_message_does_not_echo_content(self) -> None:
        secret = "password=s3cret"
        with self.assertRaises(ValueError) as ctx:
            parse_clf_lines([f"garbage {secret}"])
        self.assertNotIn(secret, str(ctx.exception))

    def test_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_lines(GIF_LINE)  # type: ignore[arg-type]

    def test_non_string_item_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_lines([GIF_LINE, None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
