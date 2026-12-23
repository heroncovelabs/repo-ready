import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser_a23p1 import (
    ClfParseError,
    ClfRecord,
    parse_line,
    parse_lines,
    parse_timestamp,
)

GOOD = '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a/b.gif HTTP/1.0" 200 2326'


class ParseLineTests(unittest.TestCase):
    def test_happy_path(self) -> None:
        rec = parse_line(GOOD)
        self.assertEqual(rec.host, "127.0.0.1")
        self.assertEqual(rec.method, "GET")
        self.assertEqual(rec.path, "/a/b.gif")
        self.assertEqual(rec.status, 200)
        self.assertEqual(rec.size, 2326)
        self.assertEqual(
            rec.timestamp,
            datetime(2000, 10, 10, 13, 55, 36, tzinfo=timezone(timedelta(hours=-7))),
        )

    def test_deterministic_and_frozen(self) -> None:
        self.assertEqual(parse_line(GOOD), parse_line(GOOD + "\n"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_line(GOOD).status = 1  # type: ignore[misc]

    def test_dash_size_is_none(self) -> None:
        rec = parse_line(GOOD.replace("2326", "-"))
        self.assertIsNone(rec.size)

    def test_zero_size_and_query_path(self) -> None:
        rec = parse_line('h - - [01/Jan/2020:00:00:00 +0000] "POST /x?a=1&b=2 HTTP/1.1" 404 0')
        self.assertEqual(rec.size, 0)
        self.assertEqual(rec.path, "/x?a=1&b=2")
        self.assertEqual(rec.method, "POST")
        self.assertIsInstance(rec, ClfRecord)

    def test_crlf_tolerated(self) -> None:
        self.assertEqual(parse_line(GOOD + "\r\n").status, 200)

    def test_invalid_lines(self) -> None:
        bad = [
            "",
            "garbage",
            GOOD + " extra",
            GOOD.replace('"GET /a/b.gif HTTP/1.0"', '"GET /a/b.gif"'),
            GOOD.replace('"GET /a/b.gif HTTP/1.0"', '"get /a/b.gif HTTP/1.0"'),
            GOOD.replace("HTTP/1.0", "FTP/1.0"),
            GOOD.replace('"GET /a/b.gif HTTP/1.0"', '"GET  /a/b.gif HTTP/1.0"'),
            GOOD.replace(" 200 ", " 20 "),
            GOOD.replace(" 200 ", " abc "),
            GOOD.replace(" 200 ", " 099 "),
            GOOD.replace(" 200 ", " 600 "),
            GOOD.replace("2326", "12x"),
            GOOD.replace("2326", "-5"),
            GOOD.replace("Oct", "Foo"),
            GOOD.replace("-0700", "0700"),
        ]
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(ClfParseError):
                    parse_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(ClfParseError):
            parse_line(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ClfParseError, ValueError))


class TimestampTests(unittest.TestCase):
    def test_positive_offset(self) -> None:
        ts = parse_timestamp("29/Feb/2024:23:59:59 +0530")
        self.assertEqual(ts.utcoffset(), timedelta(hours=5, minutes=30))
        self.assertEqual(ts.day, 29)

    def test_invalid(self) -> None:
        for text in (
            "30/Feb/2023:00:00:00 +0000",
            "29/Feb/2023:00:00:00 +0000",
            "01/Jan/2020:24:00:00 +0000",
            "01/Jan/2020:00:60:00 +0000",
            "01/Jan/2020:00:00:00 +0099",
            "01/Jan/2020 00:00:00 +0000",
            "",
        ):
            with self.subTest(text=text):
                with self.assertRaises(ClfParseError):
                    parse_timestamp(text)

    def test_non_string(self) -> None:
        with self.assertRaises(ClfParseError):
            parse_timestamp(5)  # type: ignore[arg-type]


class ParseLinesTests(unittest.TestCase):
    def test_order_preserved(self) -> None:
        recs = parse_lines([GOOD, GOOD.replace("200", "500")])
        self.assertEqual([r.status for r in recs], [200, 500])

    def test_empty(self) -> None:
        self.assertEqual(parse_lines([]), [])

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(ClfParseError, "line 2"):
            parse_lines([GOOD, ""])


if __name__ == "__main__":
    unittest.main()
