import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_160 import (
    LEVELS,
    ErrorSummary,
    LogEvent,
    LogRollupError,
    RollupBucket,
    parse_event,
    parse_jsonl,
    rollup,
    rollup_jsonl,
)


def utc(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2024, 5, 1, hour, minute, second, tzinfo=timezone.utc)


def record(
    timestamp: str = "2024-05-01T10:00:15Z",
    level: str = "info",
    service: str = "api",
    message: str = "ok",
) -> dict:
    return {"timestamp": timestamp, "level": level, "service": service, "message": message}


def jsonl(*records: dict) -> str:
    return "\n".join(json.dumps(item) for item in records)


class TestParseEvent(unittest.TestCase):
    def test_happy_path(self) -> None:
        event = parse_event(record())
        self.assertEqual(event, LogEvent(utc(10, 0, 15), "info", "api", "ok"))

    def test_normalizes_level_service_and_offset(self) -> None:
        event = parse_event(record(timestamp="2024-05-01T12:30:00+02:00", level=" ERROR ", service=" db "))
        self.assertEqual(event.timestamp, utc(10, 30))
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)
        self.assertEqual(event.level, "error")
        self.assertEqual(event.service, "db")

    def test_ignores_extra_keys_and_allows_empty_message(self) -> None:
        event = parse_event({**record(message=""), "trace_id": "abc"})
        self.assertEqual(event.message, "")

    def test_accepts_every_level(self) -> None:
        for level in LEVELS:
            self.assertEqual(parse_event(record(level=level)).level, level)

    def test_rejects_non_mapping(self) -> None:
        for value in ([], "x", None, 3):
            with self.assertRaises(LogRollupError):
                parse_event(value)  # type: ignore[arg-type]

    def test_rejects_bad_timestamp(self) -> None:
        for value in (None, "", "   ", 1714557600, "yesterday", "2024-05-01T10:00:00"):
            with self.subTest(value=value), self.assertRaisesRegex(LogRollupError, "timestamp"):
                parse_event({**record(), "timestamp": value})

    def test_rejects_bad_level(self) -> None:
        for value in (None, "", "warn", "fatal", 3):
            with self.subTest(value=value), self.assertRaisesRegex(LogRollupError, "level"):
                parse_event({**record(), "level": value})

    def test_rejects_bad_service(self) -> None:
        for value in (None, "", "  ", 7):
            with self.subTest(value=value), self.assertRaisesRegex(LogRollupError, "service"):
                parse_event({**record(), "service": value})

    def test_rejects_bad_message(self) -> None:
        for value in (None, 1, ["x"]):
            with self.subTest(value=value), self.assertRaisesRegex(LogRollupError, "message"):
                parse_event({**record(), "message": value})

    def test_missing_field(self) -> None:
        data = record()
        del data["service"]
        with self.assertRaisesRegex(LogRollupError, "service"):
            parse_event(data)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRollupError, ValueError))


class TestParseJsonl(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(parse_jsonl(""), [])
        self.assertEqual(parse_jsonl("\n  \n\t\n"), [])

    def test_parses_lines_in_order_skipping_blanks(self) -> None:
        text = jsonl(record(message="a")) + "\n\n" + jsonl(record(message="b")) + "\n"
        self.assertEqual([event.message for event in parse_jsonl(text)], ["a", "b"])

    def test_invalid_json_reports_line(self) -> None:
        text = jsonl(record()) + "\n{not json"
        with self.assertRaisesRegex(LogRollupError, r"^line 2: invalid JSON$"):
            parse_jsonl(text)

    def test_non_object_line_reports_line(self) -> None:
        with self.assertRaisesRegex(LogRollupError, r"^line 1: event must be a JSON object$"):
            parse_jsonl("[1, 2]")

    def test_invalid_event_reports_line(self) -> None:
        text = "\n" + jsonl(record(), record(level="loud"))
        with self.assertRaisesRegex(LogRollupError, r"^line 3: .*level"):
            parse_jsonl(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_jsonl(b"{}")  # type: ignore[arg-type]


class TestRollup(unittest.TestCase):
    def test_empty(self) -> None:
        result = rollup([])
        self.assertEqual(result.total_events, 0)
        self.assertEqual(result.buckets, ())
        self.assertEqual(result.level_totals, ())
        self.assertEqual(result.top_errors, ())

    def test_buckets_by_minute_service_and_level(self) -> None:
        events = [
            LogEvent(utc(10, 1, 5), "error", "web", "boom"),
            LogEvent(utc(10, 0, 59), "info", "web", "ok"),
            LogEvent(utc(10, 0, 0), "info", "web", "ok"),
            LogEvent(utc(10, 0, 30), "critical", "api", "down"),
            LogEvent(utc(10, 0, 30), "debug", "api", "trace"),
            LogEvent(utc(10, 1, 0), "error", "web", "boom"),
        ]
        result = rollup(events)
        self.assertEqual(result.total_events, 6)
        self.assertEqual(
            result.buckets,
            (
                RollupBucket(utc(10, 0), "api", "debug", 1),
                RollupBucket(utc(10, 0), "api", "critical", 1),
                RollupBucket(utc(10, 0), "web", "info", 2),
                RollupBucket(utc(10, 1), "web", "error", 2),
            ),
        )
        self.assertEqual(result.level_totals, (("debug", 1), ("info", 2), ("error", 2), ("critical", 1)))

    def test_minute_boundaries(self) -> None:
        events = [
            LogEvent(datetime(2024, 5, 1, 10, 0, 59, 999999, tzinfo=timezone.utc), "info", "a", ""),
            LogEvent(utc(10, 1, 0), "info", "a", ""),
            LogEvent(datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc), "info", "a", ""),
            LogEvent(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc), "info", "a", ""),
        ]
        minutes = [bucket.minute for bucket in rollup(events).buckets]
        self.assertEqual(
            minutes,
            [
                utc(10, 0),
                utc(10, 1),
                datetime(2024, 12, 31, 23, 59, tzinfo=timezone.utc),
                datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
            ],
        )

    def test_top_errors_ranking_and_seen_times(self) -> None:
        events = [
            LogEvent(utc(10, 5), "error", "web", "timeout"),
            LogEvent(utc(10, 1), "critical", "web", "timeout"),
            LogEvent(utc(10, 3), "error", "web", "timeout"),
            LogEvent(utc(10, 2), "error", "api", "db gone"),
            LogEvent(utc(10, 2), "error", "api", "auth"),
            LogEvent(utc(10, 4), "warning", "api", "slow"),
            LogEvent(utc(10, 4), "error", "api", "auth"),
        ]
        result = rollup(events)
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary("web", "timeout", 3, utc(10, 1), utc(10, 5)),
                ErrorSummary("api", "auth", 2, utc(10, 2), utc(10, 4)),
                ErrorSummary("api", "db gone", 1, utc(10, 2), utc(10, 2)),
            ),
        )

    def test_same_message_different_services_are_separate(self) -> None:
        events = [
            LogEvent(utc(10, 0), "error", "b", "boom"),
            LogEvent(utc(10, 0), "error", "a", "boom"),
        ]
        services = [summary.service for summary in rollup(events).top_errors]
        self.assertEqual(services, ["a", "b"])

    def test_top_n_limits(self) -> None:
        events = [LogEvent(utc(10, 0), "error", "svc", f"e{index}") for index in range(8)]
        self.assertEqual(len(rollup(events).top_errors), 5)
        self.assertEqual(rollup(events, top_n=0).top_errors, ())
        self.assertEqual([s.message for s in rollup(events, top_n=2).top_errors], ["e0", "e1"])
        self.assertEqual(len(rollup(events, top_n=100).top_errors), 8)

    def test_no_errors_means_no_summaries(self) -> None:
        events = [LogEvent(utc(10, 0), "warning", "svc", "careful")]
        self.assertEqual(rollup(events).top_errors, ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        events = [
            LogEvent(utc(10, minute % 3), LEVELS[minute % 5], f"s{minute % 2}", f"m{minute % 4}")
            for minute in range(20)
        ]
        self.assertEqual(rollup(events), rollup(list(reversed(events))))

    def test_accepts_generator(self) -> None:
        result = rollup(LogEvent(utc(10, 0), "info", "svc", "") for _ in range(3))
        self.assertEqual(result.total_events, 3)

    def test_rejects_invalid_top_n(self) -> None:
        for value in (-1, True, 1.5, "3", None):
            with self.subTest(value=value), self.assertRaisesRegex(LogRollupError, "top_n"):
                rollup([], top_n=value)  # type: ignore[arg-type]

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "LogEvent"):
            rollup([record()])  # type: ignore[list-item]


class TestRollupJsonl(unittest.TestCase):
    def test_end_to_end(self) -> None:
        text = jsonl(
            record(timestamp="2024-05-01T10:00:10Z", level="ERROR", service="api", message="boom"),
            record(timestamp="2024-05-01T12:00:40+02:00", level="error", service="api", message="boom"),
            record(timestamp="2024-05-01T10:01:00Z", level="info", service="api", message="ok"),
        )
        result = rollup_jsonl(text, top_n=1)
        self.assertEqual(result.total_events, 3)
        self.assertEqual(
            result.buckets,
            (RollupBucket(utc(10, 0), "api", "error", 2), RollupBucket(utc(10, 1), "api", "info", 1)),
        )
        self.assertEqual(result.top_errors, (ErrorSummary("api", "boom", 2, utc(10, 0, 10), utc(10, 0, 40)),))

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_jsonl("").total_events, 0)

    def test_propagates_errors(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 1"):
            rollup_jsonl("nope")
        with self.assertRaisesRegex(LogRollupError, "top_n"):
            rollup_jsonl("", top_n=-1)


if __name__ == "__main__":
    unittest.main()
