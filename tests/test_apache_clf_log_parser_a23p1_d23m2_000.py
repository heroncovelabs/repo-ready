import unittest
from datetime import timedelta

from repo_ready.apache_clf_log_parser_a23p1_d23m2_000 import (
    ClfParseError,
    parse_line,
    parse_lines,
)

GOOD = '127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326'


class TestParser(unittest.TestCase):
    def test_happy(self) -> None:
        r = parse_line(GOOD)
        self.assertEqual(r.host, "127.0.0.1")
        self.assertEqual(r.user, "frank")
        self.assertEqual(r.method, "GET")
        self.assertEqual(r.path, "/a.gif")
        self.assertEqual(r.protocol, "HTTP/1.0")
        self.assertEqual(r.status, 200)
        self.assertEqual(r.size, 2326)
        self.assertEqual(r.timestamp.utcoffset(), timedelta(hours=-7))
        self.assertEqual(r.timestamp.hour, 13)

    def test_dash_size(self) -> None:
        self.assertEqual(parse_line(GOOD.replace("2326", "-")).size, 0)

    def test_deterministic_and_trailing_newline(self) -> None:
        self.assertEqual(parse_line(GOOD + "\n"), parse_line(GOOD))

    def test_parse_lines(self) -> None:
        self.assertEqual(len(parse_lines([GOOD, GOOD])), 2)
        self.assertEqual(parse_lines([]), [])

    def test_parse_lines_error_has_number(self) -> None:
        with self.assertRaisesRegex(ClfParseError, "line 2"):
            parse_lines([GOOD, "bad"])

    def test_errors(self) -> None:
        bad = [
            "",
            "garbage",
            GOOD.replace("10/Oct", "10/Foo"),
            GOOD.replace("-0700", "bogus"),
            GOOD.replace("200", "20"),
            GOOD.replace("200", "999"),
            GOOD.replace("200", "099"),
            GOOD.replace("2326", "-5"),
            GOOD.replace("GET /a.gif HTTP/1.0", "GET /a.gif"),
            GOOD.replace("GET", "get"),
            GOOD.replace("HTTP/1.0", "FTP/1.0"),
            GOOD.replace("GET /a.gif HTTP/1.0", "GET  /a.gif HTTP/1.0"),
            GOOD + " extra",
        ]
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(ClfParseError):
                    parse_line(line)

    def test_non_string(self) -> None:
        with self.assertRaises(ClfParseError):
            parse_line(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
