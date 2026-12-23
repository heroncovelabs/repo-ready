import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser_s23p1 import (
    LogParseError,
    parse_line,
    parse_lines,
    parse_timestamp,
)

GOOD = '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326'


class TestParse(unittest.TestCase):
    def test_happy(self) -> None:
        r = parse_line(GOOD)
        self.assertEqual(r.host, "127.0.0.1")
        self.assertEqual(r.ident, "-")
        self.assertEqual(r.user, "frank")
        self.assertEqual(r.method, "GET")
        self.assertEqual(r.path, "/a.gif")
        self.assertEqual(r.protocol, "HTTP/1.0")
        self.assertEqual(r.status, 200)
        self.assertEqual(r.size, 2326)
        self.assertEqual(
            r.timestamp,
            datetime(2000, 10, 10, 13, 55, 36, tzinfo=timezone(timedelta(hours=-7))),
        )

    def test_dash_size_and_newline(self) -> None:
        r = parse_line(GOOD.replace("2326", "-") + "\n")
        self.assertIsNone(r.size)

    def test_positive_offset(self) -> None:
        t = parse_timestamp("01/Jan/2021:00:00:00 +0530")
        self.assertEqual(t.utcoffset(), timedelta(hours=5, minutes=30))

    def test_deterministic(self) -> None:
        self.assertEqual(parse_line(GOOD), parse_line(GOOD))

    def test_parse_lines(self) -> None:
        self.assertEqual(len(parse_lines([GOOD, GOOD])), 2)
        self.assertEqual(parse_lines([]), [])

    def test_parse_lines_error_number(self) -> None:
        with self.assertRaisesRegex(LogParseError, "line 2"):
            parse_lines([GOOD, ""])

    def test_invalid_lines(self) -> None:
        bad = [
            "",
            "garbage",
            GOOD + " extra",
            GOOD.replace("200", "20"),
            GOOD.replace("200", "999"),
            GOOD.replace("200", "099"),
            GOOD.replace("2326", "-5"),
            GOOD.replace("GET", "get"),
            GOOD.replace("HTTP/1.0", "FTP/1.0"),
            GOOD.replace("GET /a.gif HTTP/1.0", "GET /a.gif"),
            GOOD.replace("GET /a.gif HTTP/1.0", "GET  /a.gif HTTP/1.0"),
            GOOD.replace("Oct", "Foo"),
            GOOD.replace("-0700", "0700"),
            GOOD.replace("10/Oct", "32/Oct"),
            GOOD.replace("-0700", "-2500"),
            GOOD.replace("-0700", "-0760"),
        ]
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(LogParseError):
                    parse_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(LogParseError):
            parse_line(None)  # type: ignore[arg-type]
        with self.assertRaises(LogParseError):
            parse_timestamp(5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
