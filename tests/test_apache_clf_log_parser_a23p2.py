import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser_a23p2 import (
    ClfParseError,
    ClfRecord,
    parse_clf_line,
    parse_clf_lines,
)

SAMPLE = (
    '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] '
    '"GET /apache_pb.gif HTTP/1.0" 200 2326'
)


def make_line(
    host: str = "10.0.0.1",
    timestamp: str = "01/Jan/2024:00:00:00 +0000",
    request: str = "GET / HTTP/1.1",
    status: str = "200",
    size: str = "512",
) -> str:
    return f'{host} - - [{timestamp}] "{request}" {status} {size}'


class TestParseClfLineHappyPath(unittest.TestCase):
    def test_canonical_apache_example(self) -> None:
        record = parse_clf_line(SAMPLE)
        self.assertEqual(
            record,
            ClfRecord(
                host="127.0.0.1",
                timestamp=datetime(
                    2000, 10, 10, 13, 55, 36,
                    tzinfo=timezone(timedelta(hours=-7)),
                ),
                method="GET",
                path="/apache_pb.gif",
                protocol="HTTP/1.0",
                status=200,
                size=2326,
            ),
        )

    def test_field_types(self) -> None:
        record = parse_clf_line(SAMPLE)
        self.assertIsInstance(record.host, str)
        self.assertIsInstance(record.timestamp, datetime)
        self.assertIsInstance(record.status, int)
        self.assertIsInstance(record.size, int)

    def test_timestamp_is_timezone_aware(self) -> None:
        record = parse_clf_line(SAMPLE)
        self.assertEqual(record.timestamp.utcoffset(), timedelta(hours=-7))
        self.assertEqual(
            record.timestamp.astimezone(timezone.utc),
            datetime(2000, 10, 10, 20, 55, 36, tzinfo=timezone.utc),
        )

    def test_positive_offset_with_minutes(self) -> None:
        record = parse_clf_line(make_line(timestamp="15/Aug/2023:08:30:00 +0530"))
        self.assertEqual(
            record.timestamp.utcoffset(), timedelta(hours=5, minutes=30)
        )

    def test_negative_offset_with_minutes(self) -> None:
        record = parse_clf_line(make_line(timestamp="15/Aug/2023:08:30:00 -0930"))
        self.assertEqual(
            record.timestamp.utcoffset(), -timedelta(hours=9, minutes=30)
        )

    def test_every_month_name(self) -> None:
        months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
        for number, name in enumerate(months, start=1):
            with self.subTest(month=name):
                record = parse_clf_line(
                    make_line(timestamp=f"01/{name}/2024:00:00:00 +0000")
                )
                self.assertEqual(record.timestamp.month, number)

    def test_leap_day(self) -> None:
        record = parse_clf_line(make_line(timestamp="29/Feb/2024:23:59:59 +0000"))
        self.assertEqual(record.timestamp, datetime(
            2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc
        ))

    def test_dash_size_is_none(self) -> None:
        record = parse_clf_line(make_line(status="304", size="-"))
        self.assertIsNone(record.size)
        self.assertEqual(record.status, 304)

    def test_zero_size(self) -> None:
        self.assertEqual(parse_clf_line(make_line(size="0")).size, 0)

    def test_large_size(self) -> None:
        record = parse_clf_line(make_line(size="10737418240"))
        self.assertEqual(record.size, 10737418240)

    def test_request_without_protocol(self) -> None:
        record = parse_clf_line(make_line(request="GET /index.html"))
        self.assertEqual(record.method, "GET")
        self.assertEqual(record.path, "/index.html")
        self.assertIsNone(record.protocol)

    def test_various_methods(self) -> None:
        for method in ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"):
            with self.subTest(method=method):
                record = parse_clf_line(make_line(request=f"{method} /x HTTP/1.1"))
                self.assertEqual(record.method, method)

    def test_http2_protocol(self) -> None:
        record = parse_clf_line(make_line(request="GET / HTTP/2"))
        self.assertEqual(record.protocol, "HTTP/2")

    def test_path_with_query_string_kept_verbatim(self) -> None:
        record = parse_clf_line(
            make_line(request="GET /search?q=a%20b&page=2 HTTP/1.1")
        )
        self.assertEqual(record.path, "/search?q=a%20b&page=2")

    def test_status_boundaries(self) -> None:
        for status in ("100", "404", "500", "599"):
            with self.subTest(status=status):
                record = parse_clf_line(make_line(status=status))
                self.assertEqual(record.status, int(status))

    def test_hostname_and_ipv6_hosts(self) -> None:
        for host in ("example.com", "::1", "2001:db8::42"):
            with self.subTest(host=host):
                self.assertEqual(parse_clf_line(make_line(host=host)).host, host)

    def test_ident_and_user_fields_accepted(self) -> None:
        line = (
            '192.168.1.5 identd alice [01/Jan/2024:00:00:00 +0000] '
            '"GET / HTTP/1.1" 200 1'
        )
        self.assertEqual(parse_clf_line(line).host, "192.168.1.5")

    def test_trailing_newlines_ignored(self) -> None:
        expected = parse_clf_line(SAMPLE)
        self.assertEqual(parse_clf_line(SAMPLE + "\n"), expected)
        self.assertEqual(parse_clf_line(SAMPLE + "\r\n"), expected)

    def test_record_is_frozen(self) -> None:
        record = parse_clf_line(SAMPLE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.status = 500  # type: ignore[misc]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_clf_line(SAMPLE), parse_clf_line(SAMPLE))


class TestParseClfLineErrors(unittest.TestCase):
    def assert_invalid(self, line: str, fragment: str) -> None:
        with self.assertRaises(ClfParseError) as ctx:
            parse_clf_line(line)
        self.assertIn(fragment, str(ctx.exception))
        self.assertIsNone(ctx.exception.line_number)

    def test_non_string_rejected(self) -> None:
        for value in (None, 42, b"bytes", ["line"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_clf_line(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ClfParseError, ValueError))

    def test_empty_line(self) -> None:
        self.assert_invalid("", "does not match")

    def test_garbage_line(self) -> None:
        self.assert_invalid("not a log line", "does not match")

    def test_missing_size_field(self) -> None:
        self.assert_invalid(
            '127.0.0.1 - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" 200',
            "does not match",
        )

    def test_extra_trailing_field(self) -> None:
        self.assert_invalid(make_line() + " extra", "does not match")

    def test_unquoted_request(self) -> None:
        self.assert_invalid(
            "127.0.0.1 - - [01/Jan/2024:00:00:00 +0000] GET / HTTP/1.1 200 1",
            "does not match",
        )

    def test_missing_brackets(self) -> None:
        self.assert_invalid(
            '127.0.0.1 - - 01/Jan/2024:00:00:00 +0000 "GET / HTTP/1.1" 200 1',
            "does not match",
        )

    def test_leading_whitespace(self) -> None:
        self.assert_invalid(" " + make_line(), "does not match")

    def test_malformed_timestamps(self) -> None:
        for timestamp in (
            "",
            "2024-01-01T00:00:00Z",
            "1/Jan/2024:00:00:00 +0000",
            "01/Jan/2024:00:00:00",
            "01/Jan/2024 00:00:00 +0000",
            "01/Jan/2024:00:00:00 0000",
        ):
            with self.subTest(timestamp=timestamp):
                self.assert_invalid(make_line(timestamp=timestamp), "malformed timestamp")

    def test_unknown_month(self) -> None:
        for month in ("Foo", "jan", "JAN"):
            with self.subTest(month=month):
                self.assert_invalid(
                    make_line(timestamp=f"01/{month}/2024:00:00:00 +0000"),
                    "unknown month",
                )

    def test_impossible_dates_and_times(self) -> None:
        for timestamp in (
            "30/Feb/2024:00:00:00 +0000",
            "29/Feb/2023:00:00:00 +0000",
            "00/Jan/2024:00:00:00 +0000",
            "01/Jan/2024:24:00:00 +0000",
            "01/Jan/2024:00:60:00 +0000",
            "01/Jan/2024:00:00:60 +0000",
        ):
            with self.subTest(timestamp=timestamp):
                self.assert_invalid(
                    make_line(timestamp=timestamp), "invalid date or time"
                )

    def test_invalid_timezone_offset(self) -> None:
        for offset in ("+2400", "-0060"):
            with self.subTest(offset=offset):
                self.assert_invalid(
                    make_line(timestamp=f"01/Jan/2024:00:00:00 {offset}"),
                    "invalid timezone offset",
                )

    def test_malformed_request_lines(self) -> None:
        for request in ("", "-", "GET", "GET  /", "GET / HTTP/1.1 extra"):
            with self.subTest(request=request):
                self.assert_invalid(make_line(request=request), "malformed request")

    def test_invalid_method(self) -> None:
        for method in ("get", "G3T", "GET!"):
            with self.subTest(method=method):
                self.assert_invalid(
                    make_line(request=f"{method} / HTTP/1.1"), "invalid request method"
                )

    def test_invalid_protocol(self) -> None:
        for protocol in ("HTTP", "FTP/1.0", "http/1.1", "HTTP/x"):
            with self.subTest(protocol=protocol):
                self.assert_invalid(
                    make_line(request=f"GET / {protocol}"), "invalid request protocol"
                )

    def test_invalid_status(self) -> None:
        for status in ("-", "abc", "99", "099", "600", "2000", "20"):
            with self.subTest(status=status):
                self.assert_invalid(make_line(status=status), "status code")

    def test_invalid_size(self) -> None:
        for size in ("-1", "abc", "1.5", "12kb", "--"):
            with self.subTest(size=size):
                self.assert_invalid(make_line(size=size), "byte size")

    def test_error_message_does_not_echo_content(self) -> None:
        secret = "hunter2"
        line = make_line(request=f"get /login?password={secret} HTTP/1.1")
        with self.assertRaises(ClfParseError) as ctx:
            parse_clf_line(line)
        self.assertNotIn(secret, str(ctx.exception))


class TestParseClfLines(unittest.TestCase):
    def test_parses_in_order(self) -> None:
        lines = [
            make_line(host="a", request="GET /1 HTTP/1.1"),
            make_line(host="b", request="POST /2 HTTP/1.1", status="201"),
            make_line(host="c", request="DELETE /3 HTTP/1.1", size="-"),
        ]
        records = parse_clf_lines(lines)
        self.assertEqual([r.host for r in records], ["a", "b", "c"])
        self.assertEqual([r.method for r in records], ["GET", "POST", "DELETE"])
        self.assertEqual([r.status for r in records], [200, 201, 200])
        self.assertEqual([r.size for r in records], [512, 512, None])

    def test_accepts_splitlines_and_generators(self) -> None:
        text = SAMPLE + "\n" + make_line() + "\n"
        from_list = parse_clf_lines(text.splitlines())
        from_gen = parse_clf_lines(line for line in text.splitlines(keepends=True))
        self.assertEqual(from_list, from_gen)
        self.assertEqual(len(from_list), 2)

    def test_empty_input(self) -> None:
        self.assertEqual(parse_clf_lines([]), [])

    def test_blank_lines_skipped(self) -> None:
        records = parse_clf_lines(["", SAMPLE, "   ", "\n", make_line()])
        self.assertEqual(len(records), 2)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(ClfParseError) as ctx:
            parse_clf_lines([SAMPLE, "", make_line(status="999")])
        self.assertEqual(ctx.exception.line_number, 3)
        self.assertTrue(str(ctx.exception).startswith("line 3: "))
        self.assertIn("status code", str(ctx.exception))

    def test_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_lines(SAMPLE)

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            parse_clf_lines([SAMPLE, 7])  # type: ignore[list-item]
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
