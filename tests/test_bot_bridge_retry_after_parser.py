import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.bot_bridge_retry_after_parser import (
    DEFAULT_MAX_DELAY,
    RetryAfterError,
    clamp_delay,
    parse_retry_after,
)

NOW = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
DATE = "Wed, 01 Jan 2025 12:01:30 GMT"


class TestDeltaSeconds(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(parse_retry_after("120", NOW), 120.0)

    def test_zero_and_whitespace(self) -> None:
        self.assertEqual(parse_retry_after("  0 ", NOW), 0.0)

    def test_clamped_high(self) -> None:
        self.assertEqual(parse_retry_after("99999", NOW), DEFAULT_MAX_DELAY)
        self.assertEqual(parse_retry_after("50", NOW, max_delay=10), 10.0)

    def test_clamped_low(self) -> None:
        self.assertEqual(parse_retry_after("1", NOW, min_delay=5), 5.0)

    def test_invalid(self) -> None:
        for bad in ["-5", "1.5", "abc", "", "   ", "1e3", "+5", None]:
            self.assertIsNone(parse_retry_after(bad, NOW), bad)


class TestHttpDate(unittest.TestCase):
    def test_future(self) -> None:
        self.assertEqual(parse_retry_after(DATE, NOW), 90.0)

    def test_past_gives_min(self) -> None:
        past = "Wed, 01 Jan 2025 11:00:00 GMT"
        self.assertEqual(parse_retry_after(past, NOW), 0.0)
        self.assertEqual(parse_retry_after(past, NOW, min_delay=2), 2.0)

    def test_far_future_clamped(self) -> None:
        self.assertEqual(
            parse_retry_after("Fri, 01 Jan 2100 00:00:00 GMT", NOW), DEFAULT_MAX_DELAY
        )

    def test_non_utc_now(self) -> None:
        tz = timezone(timedelta(hours=5))
        self.assertEqual(parse_retry_after(DATE, NOW.astimezone(tz)), 90.0)

    def test_malformed_date(self) -> None:
        self.assertIsNone(parse_retry_after("Not a date at all", NOW))
        self.assertIsNone(parse_retry_after("Wed, 99 Foo 2025 99:99:99 GMT", NOW))


class TestBounds(unittest.TestCase):
    def test_clamp_delay(self) -> None:
        self.assertEqual(clamp_delay(-3), 0.0)
        self.assertEqual(clamp_delay(5, 1, 10), 5.0)
        self.assertEqual(clamp_delay(50, 1, 10), 10.0)

    def test_invalid_bounds(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after("1", NOW, min_delay=-1)
        with self.assertRaises(RetryAfterError):
            parse_retry_after("1", NOW, min_delay=10, max_delay=5)
        with self.assertRaises(RetryAfterError):
            clamp_delay(1, 0, float("inf"))
        with self.assertRaises(RetryAfterError):
            clamp_delay(1, float("nan"), 5)

    def test_naive_now(self) -> None:
        with self.assertRaises(RetryAfterError):
            parse_retry_after("1", datetime(2025, 1, 1))


if __name__ == "__main__":
    unittest.main()
