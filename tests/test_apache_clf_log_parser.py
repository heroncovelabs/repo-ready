import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser import (
    ClfParseError,
    ClfRecord,
    parse_clf_line,
    parse_clf_lines,
    parse_clf_timestamp,
)

SAMPLE = (
    '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] '
    '"GET /apache_pb.gif HTTP/1.0" 200 2326'
)


class TestParseClfLine(unittest.TestCase):
    def test_canonical_example(self) -> None:
        record = parse_clf_line(SAMPLE)
        self.assertEqual(
            record,
            ClfRecord(
                host="127.0.0.1",
                timestamp=datetime(
                    2000, 10, 10, 13, 55, 36,
                    tzinfo=timezone(-timedelta(hours=7)),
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
        self.assertIsInstance(record.status, int)
        self.assertIsInstance(record.size, int)
        self.assertIsNotNone(record.timestamp.tzinfo)

    def test_record_is_immutable(self) -> None:
        record = parse_clf_line(SAMPLE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.status = 500  # type: ignore[misc]

    def test_dash_size_is_zero(self) -> None:
        line = 'h - - [01/Jan/2024:00:00:00 +0000] "HEAD / HTTP/1.1" 304 -'
        record = parse_clf_line(line)
        self.assertEqual(record.size, 0)
        self.assertEqual(record.status, 304)
        self.assertEqual(record.method, "HEAD")

    def test_trailing_newlines_ignored(self) -> None:
        self.assertEqual(parse_clf_line(SAMPLE + "\n"), parse_clf_line(SAMPLE))
        self.assertEqual(parse_clf_line(SAMPLE + "\r\n"), parse_clf_line(SAMPLE))

    def test_request_without_protocol(self) -> None:
        line = 'h - - [01/Jan/2024:00:00:00 +0000] "GET /index.html" 200 10'
        record = parse_clf_line(line)
        self.assertEqual(record.path, "/index.html")
        self.assertIsNone(record.protocol)

    def test_hostname_and_query_string(self) -> None:
        line = (
            'www.example.com - - [31/Dec/1999:23:59:59 +0530] '
            '"POST /search?q=a&b=c HTTP/2" 201 0'
        )
        record = parse_clf_line(line)
        self.assertEqual(record.host, "www.example.com")
        self.assertEqual(record.path, "/search?q=a&b=c")
        self.assertEqual(record.protocol, "HTTP/2")
        self.assertEqual(
            record.timestamp.utcoffset(), timedelta(hours=5, minutes=30)
        )

    def test_ipv6_host(self) -> None:
        line = '::1 - - [01/Feb/2024:12:00:00 +0000] "GET / HTTP/1.1" 200 5'
        self.assertEqual(parse_clf_line(line).host, "::1")

    def test_escaped_quote_in_path(self) -> None:
        line = (
            'h - - [01/Jan/2024:00:00:00 +0000] '
            '"GET /a\\"b HTTP/1.1" 404 12'
        )
        self.assertEqual(parse_clf_line(line).path, '/a\\"b')

    def test_status_bounds(self) -> None:
        template = 'h - - [01/Jan/2024:00:00:00 +0000] "GET / HTTP/1.1" {} 1'
        self.assertEqual(parse_clf_line(template.format(100)).status, 100)
        self.assertEqual(parse_clf_line(template.format(599)).status, 599)
        for status in ("099", "600", "999"):
            with self.subTest(status=status):
                with self.assertRaises(ClfParseError):
                    parse_clf_line(template.format(status))

    def test_deterministic(self) -> None:
        self.assertEqual(parse_clf_line(SAMPLE), parse_clf_line(SAMPLE))

    def test_malformed_lines_rejected(self) -> None:
        bad_lines = [
            "",
            "garbage",
            SAMPLE.replace("[", ""),
            SAMPLE.replace('"GET', "GET"),
            SAMPLE.replace(" 2326", ""),
            SAMPLE.replace(" 2326", " abc"),
            SAMPLE.replace(" 200 ", " 20 "),
            SAMPLE + " extra",
            " " + SAMPLE,
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                with self.assertRaises(ClfParseError):
                    parse_clf_line(line)

    def test_malformed_request_rejected(self) -> None:
        template = 'h - - [01/Jan/2024:00:00:00 +0000] "{}" 400 0'
        for request in (
            "",
            "-",
            "GET",
            "get / HTTP/1.1",
            "GET  /",
            "GET / HTTP/1.1 extra",
            "GET / FTP/1.0",
        ):
            with self.subTest(request=request):
                with self.assertRaises(ClfParseError):
                    parse_clf_line(template.format(request))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_line(b"bytes")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_clf_line("nope")


class TestParseClfTimestamp(unittest.TestCase):
    def test_utc(self) -> None:
        self.assertEqual(
            parse_clf_timestamp("29/Feb/2024:01:02:03 +0000"),
            datetime(2024, 2, 29, 1, 2, 3, tzinfo=timezone.utc),
        )

    def test_month_case_insensitive(self) -> None:
        self.assertEqual(
            parse_clf_timestamp("05/MAY/2024:00:00:00 +0000").month, 5
        )

    def test_all_months(self) -> None:
        months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        for number, name in enumerate(months, start=1):
            with self.subTest(month=name):
                value = f"01/{name}/2024:00:00:00 +0000"
                self.assertEqual(parse_clf_timestamp(value).month, number)

    def test_invalid_timestamps(self) -> None:
        for value in (
            "",
            "10/Oct/2000:13:55:36",
            "10/Oct/2000 13:55:36 -0700",
            "10/Foo/2000:13:55:36 -0700",
            "30/Feb/2024:00:00:00 +0000",
            "10/Oct/2000:24:00:00 +0000",
            "10/Oct/2000:13:60:00 +0000",
            "10/Oct/2000:13:55:36 +2400",
            "10/Oct/2000:13:55:36 +0060",
            "1/Oct/2000:13:55:36 +0000",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ClfParseError):
                    parse_clf_timestamp(value)

    def test_invalid_timestamp_in_line(self) -> None:
        with self.assertRaises(ClfParseError):
            parse_clf_line(SAMPLE.replace("Oct", "Xyz"))


class TestParseClfLines(unittest.TestCase):
    def test_multiple_lines_in_order_skipping_blanks(self) -> None:
        second = 'b - - [01/Jan/2024:00:00:00 +0000] "PUT /x HTTP/1.1" 500 -'
        records = parse_clf_lines([SAMPLE + "\n", "\n", "   ", second])
        self.assertEqual([r.host for r in records], ["127.0.0.1", "b"])
        self.assertEqual([r.status for r in records], [200, 500])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_clf_lines([]), [])

    def test_accepts_generator(self) -> None:
        records = parse_clf_lines(line for line in [SAMPLE])
        self.assertEqual(len(records), 1)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(ClfParseError) as ctx:
            parse_clf_lines([SAMPLE, "", "broken line"])
        self.assertEqual(ctx.exception.line_number, 3)
        self.assertTrue(str(ctx.exception).startswith("line 3: "))

    def test_single_line_error_has_no_line_number(self) -> None:
        with self.assertRaises(ClfParseError) as ctx:
            parse_clf_line("broken")
        self.assertIsNone(ctx.exception.line_number)

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_clf_lines([SAMPLE, None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
