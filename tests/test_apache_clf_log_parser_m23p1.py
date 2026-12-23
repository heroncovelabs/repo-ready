from __future__ import annotations

import dataclasses
import io
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.apache_clf_log_parser_m23p1 import (
    ClfRecord,
    parse_clf_line,
    parse_clf_lines,
)

STAMP = "10/Oct/2000:13:55:36 -0700"


def clf(
    host: str = "127.0.0.1",
    stamp: str = STAMP,
    request: str = "GET /apache_pb.gif HTTP/1.0",
    status: str = "200",
    size: str = "2326",
) -> str:
    return f'{host} - frank [{stamp}] "{request}" {status} {size}'


class TestParseClfLine(unittest.TestCase):
    def test_documented_example(self) -> None:
        self.assertEqual(
            parse_clf_line(clf()),
            ClfRecord(
                host="127.0.0.1",
                timestamp=datetime(
                    2000, 10, 10, 13, 55, 36, tzinfo=timezone(timedelta(hours=-7))
                ),
                method="GET",
                path="/apache_pb.gif",
                status=200,
                size=2326,
            ),
        )

    def test_record_is_frozen(self) -> None:
        record = parse_clf_line(clf())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.status = 500  # type: ignore[misc]

    def test_hosts(self) -> None:
        for host in ("example.com", "2001:db8::1", "::1"):
            with self.subTest(host=host):
                self.assertEqual(parse_clf_line(clf(host=host)).host, host)

    def test_positive_fractional_offset(self) -> None:
        record = parse_clf_line(clf(stamp="01/Jan/2024:00:00:00 +0530"))
        self.assertEqual(record.timestamp.utcoffset(), timedelta(hours=5, minutes=30))
        self.assertEqual(
            record.timestamp.astimezone(timezone.utc),
            datetime(2023, 12, 31, 18, 30, tzinfo=timezone.utc),
        )

    def test_every_month(self) -> None:
        names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        for number, name in enumerate(names, start=1):
            with self.subTest(month=name):
                record = parse_clf_line(clf(stamp=f"05/{name}/2024:01:02:03 +0000"))
                self.assertEqual(record.timestamp.month, number)

    def test_path_is_kept_as_logged(self) -> None:
        for path in ("/a%20b?q=1&r=[2]", '/say\\"hi\\"', "/back\\\\slash", "*"):
            with self.subTest(path=path):
                record = parse_clf_line(clf(request=f"GET {path} HTTP/1.1"))
                self.assertEqual(record.path, path)

    def test_methods_and_protocols(self) -> None:
        cases = {
            "POST /x HTTP/1.1": "POST",
            "OPTIONS * HTTP/2": "OPTIONS",
            "M-SEARCH * HTTP/2.0": "M-SEARCH",
            "GET /": "GET",
        }
        for request, method in cases.items():
            with self.subTest(request=request):
                self.assertEqual(parse_clf_line(clf(request=request)).method, method)

    def test_dash_size_is_zero(self) -> None:
        record = parse_clf_line(clf(status="304", size="-"))
        self.assertEqual((record.status, record.size), (304, 0))

    def test_single_line_ending_is_ignored(self) -> None:
        for ending in ("\n", "\r\n"):
            with self.subTest(ending=ending):
                self.assertEqual(
                    parse_clf_line(clf() + ending), parse_clf_line(clf())
                )

    def test_malformed_lines_are_rejected(self) -> None:
        lines = {
            "empty": "",
            "leading space": " " + clf(),
            "trailing space": clf() + " ",
            "two newlines": clf() + "\n\n",
            "combined format": clf() + ' "-" "curl/8.0"',
            "missing authuser": f'h - [{STAMP}] "GET / HTTP/1.0" 200 1',
            "empty request": clf(request="-"),
            "no target": clf(request="GET"),
            "space in target": clf(request="GET /a b HTTP/1.0"),
            "unescaped quote": clf(request='GET /a"b HTTP/1.0'),
            "bad protocol": clf(request="GET / FTP/1.0"),
            "short status": clf(status="20"),
            "status out of range": clf(status="600"),
            "negative size": clf(size="-1"),
            "text size": clf(size="big"),
            "huge size": clf(size="9" * 5000),
            "non-ascii digits": clf(size="\u0661\u0662"),
            "no offset": clf(stamp="10/Oct/2000:13:55:36"),
        }
        for label, line in lines.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, "Common Log Format"):
                    parse_clf_line(line)

    def test_impossible_timestamps_are_rejected(self) -> None:
        stamps = (
            "30/Feb/2024:00:00:00 +0000",
            "29/Feb/2023:00:00:00 +0000",
            "01/Foo/2024:00:00:00 +0000",
            "01/jan/2024:00:00:00 +0000",
            "01/Jan/0000:00:00:00 +0000",
            "01/Jan/2024:24:00:00 +0000",
            "01/Jan/2024:00:60:00 +0000",
            "01/Jan/2024:00:00:00 +0060",
            "01/Jan/2024:00:00:00 +2400",
        )
        for stamp in stamps:
            with self.subTest(stamp=stamp):
                with self.assertRaisesRegex(ValueError, "^invalid timestamp$"):
                    parse_clf_line(clf(stamp=stamp))

    def test_error_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_clf_line(clf(host="secret.internal", status="abc"))
        self.assertNotIn("secret", str(caught.exception))

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, b"line", 7):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_clf_line(value)  # type: ignore[arg-type]


class TestParseClfLines(unittest.TestCase):
    def test_file_like_input_keeps_order_and_skips_blanks(self) -> None:
        stream = io.StringIO(f"{clf(host='b')}\n\n   \n{clf(host='a')}\n")
        self.assertEqual([r.host for r in parse_clf_lines(stream)], ["b", "a"])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_clf_lines([]), ())

    def test_error_reports_physical_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "^line 3: not a Common Log"):
            parse_clf_lines([clf(), "", "garbage"])

    def test_wrong_types_raise_type_error(self) -> None:
        for value in (clf(), b"data", [None]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_clf_lines(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
