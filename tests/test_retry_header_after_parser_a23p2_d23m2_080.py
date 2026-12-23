import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retry_header_after_parser_a23p2_d23m2_080 import (
    RetryAfterError,
    parse_retry_after,
    retry_after_seconds,
)

NOW = datetime(1994, 11, 6, 8, 49, 37, tzinfo=timezone.utc)
DATE = "Sun, 06 Nov 1994 08:49:37 GMT"


class TestRetryAfter(unittest.TestCase):
    def test_delta(self) -> None:
        self.assertEqual(parse_retry_after("120", NOW), timedelta(seconds=120))
        self.assertEqual(parse_retry_after(" 0 ", NOW), timedelta(0))

    def test_date_future(self) -> None:
        earlier = NOW - timedelta(seconds=30)
        self.assertEqual(parse_retry_after(DATE, earlier), timedelta(seconds=30))
        self.assertEqual(retry_after_seconds(DATE, earlier), 30)

    def test_date_past_and_now(self) -> None:
        self.assertEqual(parse_retry_after(DATE, NOW), timedelta(0))
        self.assertEqual(
            parse_retry_after(DATE, NOW + timedelta(hours=1)), timedelta(0))

    def test_rounding_up(self) -> None:
        now = NOW - timedelta(seconds=1, milliseconds=1)
        self.assertEqual(retry_after_seconds(DATE, now), 2)

    def test_seconds_int(self) -> None:
        self.assertEqual(retry_after_seconds("7", NOW), 7)

    def test_invalid_values(self) -> None:
        for bad in ["", "  ", "-1", "+5", "1.5", "abc", "1e3", "\u0661\u0662",
                    "9" * 30,
                    "Sun, 06 Nov 1994 08:49:37 UTC",
                    "Mon, 06 Nov 1994 08:49:37 GMT",
                    "Sun, 31 Nov 1994 08:49:37 GMT",
                    "Sun, 06 Nov 1994 25:49:37 GMT",
                    "Sun, 6 Nov 1994 08:49:37 GMT"]:
            with self.subTest(bad=bad):
                with self.assertRaises(RetryAfterError):
                    parse_retry_after(bad, NOW)

    def test_non_string(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after(5, NOW)  # type: ignore[arg-type]

    def test_bad_clock(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after("1", datetime(2020, 1, 1))
        with self.assertRaises(RetryAfterError):
            parse_retry_after(
                "1", datetime(2020, 1, 1, tzinfo=timezone(timedelta(hours=1))))
        with self.assertRaises(RetryAfterError):
            parse_retry_after("1", "now")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
