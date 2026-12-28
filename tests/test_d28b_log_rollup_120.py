import json
import random
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_120 import (
    LEVELS,
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_event,
    parse_jsonl,
    parse_timestamp,
    rollup,
    rollup_jsonl,
)

UTC = timezone.utc


def at(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 1, 2, 3, minute, second, tzinfo=UTC)


def record(timestamp: str, level: str, service: str, message: str = "ok", **extra: object) -> dict:
    return {"timestamp": timestamp, "level": level, "service": service, "message": message, **extra}


def jsonl(*records: object) -> str:
    return "\n".join(json.dumps(item) for item in records) + "\n"


SAMPLE = jsonl(
    record("2026-01-02T03:04:05Z", "info", "api", "request"),
    record("2026-01-02T03:04:59.999Z", "ERROR", "api", "db timeout"),
    record("2026-01-02T03:05:00Z", "error", "api", "db timeout"),
    record("2026-01-02T04:05:30+01:00", "CRITICAL", "worker", "oom", pid=7),
    record("2026-01-02T03:06:00Z", "warning", " worker ", "slow"),
    record("2026-01-02T03:06:10Z", "Error", "worker", "oom"),
)


class TestParseTimestamp(unittest.TestCase):
    def test_normalizes_offsets_to_utc(self) -> None:
        self.assertEqual(parse_timestamp("2026-01-02T03:04:05Z"), at(4, 5))
        self.assertEqual(parse_timestamp("2026-01-02T05:04:05+02:00"), at(4, 5))
        self.assertEqual(parse_timestamp(" 2026-01-02T03:04:05.250000+00:00 "), at(4, 5) + timedelta(milliseconds=250))

    def test_rejects_invalid_timestamps(self) -> None:
        for value in ("", "  ", "yesterday", "2026-13-01T00:00:00Z", "2026-01-02T03:04:05", 1700000000, None):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_timestamp(value)


class TestLogEvent(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        local = datetime(2026, 1, 2, 4, 4, 5, tzinfo=timezone(timedelta(hours=1)))
        event = LogEvent(local, "warning", "  api ", "")
        self.assertEqual(event, LogEvent(at(4, 5), "WARNING", "api", ""))
        self.assertIs(event.timestamp.tzinfo, UTC)
        self.assertEqual(event.minute, at(4))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            (datetime(2026, 1, 2), "INFO", "api", "m"),
            ("2026-01-02T03:04:05Z", "INFO", "api", "m"),
            (at(0), "WARN", "api", "m"),
            (at(0), "", "api", "m"),
            (at(0), 3, "api", "m"),
            (at(0), "INFO", "", "m"),
            (at(0), "INFO", "   ", "m"),
            (at(0), "INFO", None, "m"),
            (at(0), "INFO", "api", None),
            (at(0), "INFO", "api", 5),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LogRollupError):
                LogEvent(*args)


class TestParseEvent(unittest.TestCase):
    def test_ignores_extra_fields(self) -> None:
        event = parse_event(record("2026-01-02T03:04:05Z", "debug", "api", "hi", trace_id="abc"))
        self.assertEqual(event, LogEvent(at(4, 5), "DEBUG", "api", "hi"))

    def test_rejects_non_objects_and_missing_fields(self) -> None:
        for value in ([], "x", None, 3):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_event(value)
        with self.assertRaisesRegex(LogRollupError, "missing field\\(s\\): level, message"):
            parse_event({"timestamp": "2026-01-02T03:04:05Z", "service": "api"})


class TestParseJsonl(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(parse_jsonl(""), ())
        self.assertEqual(parse_jsonl("\n  \n\t\n"), ())

    def test_parses_lines_in_order_with_crlf(self) -> None:
        text = jsonl(record("2026-01-02T03:01:00Z", "INFO", "b"), record("2026-01-02T03:00:00Z", "INFO", "a"))
        events = parse_jsonl(text.replace("\n", "\r\n"))
        self.assertEqual([event.service for event in events], ["b", "a"])

    def test_errors_report_line_numbers(self) -> None:
        good = json.dumps(record("2026-01-02T03:00:00Z", "INFO", "a"))
        cases = {
            good + "\n\n{not json\n": "line 3: invalid JSON",
            good + "\n[1, 2]\n": "line 2: log event must be a JSON object",
            json.dumps(record("2026-01-02T03:00:00Z", "FATAL", "a")): "line 1: level must be one of",
            json.dumps(record("2026-01-02T03:00:00", "INFO", "a")): "line 1: timestamp must include a UTC offset",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(LogRollupError, message):
                parse_jsonl(text)

    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"{}", ["{}"]):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_jsonl(value)


class TestRollup(unittest.TestCase):
    def test_empty_events(self) -> None:
        self.assertEqual(rollup([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_jsonl(""), LogRollup(0, (), (), (), ()))

    def test_happy_path(self) -> None:
        result = rollup_jsonl(SAMPLE)
        self.assertEqual(result.total, 6)
        self.assertEqual(result.by_level, (("INFO", 1), ("WARNING", 1), ("ERROR", 3), ("CRITICAL", 1)))
        self.assertEqual(result.by_service, (("api", 3), ("worker", 3)))
        self.assertEqual(
            result.buckets,
            (
                BucketCount(at(4), "api", "INFO", 1),
                BucketCount(at(4), "api", "ERROR", 1),
                BucketCount(at(5), "api", "ERROR", 1),
                BucketCount(at(5), "worker", "CRITICAL", 1),
                BucketCount(at(6), "worker", "WARNING", 1),
                BucketCount(at(6), "worker", "ERROR", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary("api", "db timeout", 2, at(4, 59) + timedelta(milliseconds=999), at(5)),
                ErrorSummary("worker", "oom", 2, at(5, 30), at(6, 10)),
            ),
        )

    def test_minute_boundaries(self) -> None:
        events = [
            LogEvent(at(0), "INFO", "a", "m"),
            LogEvent(at(0, 59) + timedelta(microseconds=999_999), "INFO", "a", "m"),
            LogEvent(at(1), "INFO", "a", "m"),
        ]
        self.assertEqual(
            rollup(events).buckets,
            (BucketCount(at(0), "a", "INFO", 2), BucketCount(at(1), "a", "INFO", 1)),
        )

    def test_buckets_merge_events_with_different_offsets(self) -> None:
        plus_two = datetime(2026, 1, 2, 5, 0, 30, tzinfo=timezone(timedelta(hours=2)))
        events = [LogEvent(at(0, 10), "INFO", "a", "m"), LogEvent(plus_two, "INFO", "a", "m")]
        self.assertEqual(rollup(events).buckets, (BucketCount(at(0), "a", "INFO", 2),))

    def test_top_errors_ordering_and_limit(self) -> None:
        events = [
            LogEvent(at(0), "ERROR", "b", "x"),
            LogEvent(at(0), "ERROR", "a", "y"),
            LogEvent(at(0), "ERROR", "a", "x"),
            LogEvent(at(1), "CRITICAL", "c", "z"),
            LogEvent(at(2), "CRITICAL", "c", "z"),
            LogEvent(at(2), "WARNING", "c", "z"),
        ]
        keys = [(s.service, s.message, s.count) for s in rollup(events).top_errors]
        self.assertEqual(keys, [("c", "z", 2), ("a", "x", 1), ("a", "y", 1), ("b", "x", 1)])
        self.assertEqual(len(rollup(events, top_n=2).top_errors), 2)
        self.assertEqual(rollup(events, top_n=0).top_errors, ())
        self.assertEqual(len(rollup(events, top_n=100).top_errors), 4)

    def test_no_errors_gives_empty_summary(self) -> None:
        events = [LogEvent(at(0), level, "a", "m") for level in ("DEBUG", "INFO", "WARNING")]
        result = rollup(events)
        self.assertEqual(result.top_errors, ())
        self.assertEqual(result.by_level, (("DEBUG", 1), ("INFO", 1), ("WARNING", 1)))

    def test_order_independent(self) -> None:
        events = list(parse_jsonl(SAMPLE))
        expected = rollup(events)
        shuffled = events[:]
        random.Random(120).shuffle(shuffled)
        self.assertEqual(rollup(shuffled), expected)
        self.assertEqual(rollup(reversed(events)), expected)
        self.assertEqual(rollup(event for event in events), expected)

    def test_by_level_follows_severity(self) -> None:
        events = [LogEvent(at(0), level, "a", "m") for level in reversed(LEVELS)]
        self.assertEqual([level for level, _ in rollup(events).by_level], list(LEVELS))

    def test_rejects_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup([], top_n=top_n)

    def test_rejects_invalid_events(self) -> None:
        for events in ("abc", {"a": 1}, [record("2026-01-02T03:00:00Z", "INFO", "a")], [None]):
            with self.subTest(events=events), self.assertRaises(LogRollupError):
                rollup(events)


if __name__ == "__main__":
    unittest.main()
