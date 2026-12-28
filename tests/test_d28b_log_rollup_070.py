import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_070 import (
    LEVELS,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    RollupBucket,
    parse_jsonl,
    parse_line,
    rollup_events,
    rollup_jsonl,
)


def line(
    timestamp: str = "2024-05-01T12:00:30Z",
    level: str = "info",
    service: str = "api",
    message: str = "ok",
    **extra: object,
) -> str:
    record = {"timestamp": timestamp, "level": level, "service": service, "message": message}
    return json.dumps({**record, **extra})


def utc(minute: int, second: int = 0) -> datetime:
    return datetime(2024, 5, 1, 12, minute, second, tzinfo=timezone.utc)


SAMPLE = "\n".join(
    [
        line("2024-05-01T12:00:05Z", "info", "api", "request"),
        line("2024-05-01T12:00:59.999Z", "error", "api", "timeout"),
        line("2024-05-01T12:01:00Z", "error", "api", "timeout"),
        line("2024-05-01T12:00:10Z", "WARNING", "db", "slow query"),
        line("2024-05-01T12:00:20Z", "critical", "db", "disk full"),
        line("2024-05-01T12:00:30Z", "info", "api", "request"),
    ]
)


class TestParseLine(unittest.TestCase):
    def test_valid_line(self) -> None:
        event = parse_line(line(level="Error", service="  api  ", extra_field=1))
        self.assertEqual(event, LogEvent(utc(0, 30), "error", "api", "ok"))
        self.assertEqual(event.minute, "2024-05-01T12:00Z")

    def test_offset_is_converted_to_utc(self) -> None:
        event = parse_line(line(timestamp="2024-05-01T14:05:00+02:00"))
        self.assertEqual(event.timestamp, utc(5))
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)
        self.assertEqual(event.minute, "2024-05-01T12:05Z")

    def test_offset_can_change_the_day(self) -> None:
        event = parse_line(line(timestamp="2024-05-01T23:59:59-01:00"))
        self.assertEqual(event.minute, "2024-05-02T00:59Z")

    def test_empty_message_allowed(self) -> None:
        self.assertEqual(parse_line(line(message="")).message, "")

    def test_every_level_accepted(self) -> None:
        for level in LEVELS:
            with self.subTest(level=level):
                self.assertEqual(parse_line(line(level=level.upper())).level, level)

    def test_event_is_frozen(self) -> None:
        event = parse_line(line())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "error"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, expected: str, line_number: int = 1) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_line(text, line_number)
        self.assertEqual(str(ctx.exception), expected)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_json(self) -> None:
        self.assert_error("{not json", "line 1: not valid JSON")

    def test_non_string_line(self) -> None:
        for value in (b"{}", None, 1):
            with self.subTest(value=value):
                self.assert_error(value, "line 1: expected a str")  # type: ignore[arg-type]

    def test_non_object(self) -> None:
        for text in ("[]", "1", '"x"', "null"):
            with self.subTest(text=text):
                self.assert_error(text, "line 7: expected a JSON object", 7)

    def test_missing_fields(self) -> None:
        for field in ("timestamp", "level", "service", "message"):
            with self.subTest(field=field):
                record = json.loads(line())
                del record[field]
                self.assert_error(json.dumps(record), f"line 1: missing field '{field}'")

    def test_non_string_fields(self) -> None:
        for field in ("timestamp", "level", "service", "message"):
            for value in (None, 1, True, ["x"]):
                with self.subTest(field=field, value=value):
                    record = {**json.loads(line()), field: value}
                    self.assert_error(
                        json.dumps(record), f"line 1: field '{field}' must be a string"
                    )

    def test_bad_timestamp(self) -> None:
        for value in ("", "yesterday", "2024-13-01T00:00:00Z"):
            with self.subTest(value=value):
                self.assert_error(
                    line(timestamp=value), "line 1: field 'timestamp' is not ISO 8601"
                )

    def test_naive_timestamp(self) -> None:
        self.assert_error(
            line(timestamp="2024-05-01T12:00:00"),
            "line 1: field 'timestamp' must include a UTC offset",
        )

    def test_unknown_level(self) -> None:
        for value in ("warn", "fatal", ""):
            with self.subTest(value=value):
                self.assert_error(
                    line(level=value),
                    "line 1: field 'level' must be one of debug, info, warning, error, critical",
                )

    def test_blank_service(self) -> None:
        self.assert_error(line(service="   "), "line 1: field 'service' must not be empty")

    def test_error_does_not_leak_contents(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_line(line(level="hunter2"))
        self.assertNotIn("hunter2", str(ctx.exception))


class TestParseJsonl(unittest.TestCase):
    def test_empty_and_blank_text(self) -> None:
        for text in ("", "\n", "  \n\t\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_jsonl(text), ())

    def test_skips_blank_lines_and_keeps_order(self) -> None:
        text = "\n" + line(message="a") + "\n\n" + line(message="b") + "\r\n"
        self.assertEqual([e.message for e in parse_jsonl(text)], ["a", "b"])

    def test_error_reports_physical_line_number(self) -> None:
        text = line() + "\n\n" + "oops"
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl(text)
        self.assertEqual(str(ctx.exception), "line 3: not valid JSON")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_jsonl(b"{}")  # type: ignore[arg-type]


class TestRollup(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(rollup_events([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_jsonl(""), LogRollup(0, (), (), (), ()))

    def test_sample_rollup(self) -> None:
        result = rollup_jsonl(SAMPLE)
        self.assertEqual(result.total_events, 6)
        self.assertEqual(
            result.buckets,
            (
                RollupBucket("2024-05-01T12:00Z", "api", "info", 2),
                RollupBucket("2024-05-01T12:00Z", "api", "error", 1),
                RollupBucket("2024-05-01T12:00Z", "db", "warning", 1),
                RollupBucket("2024-05-01T12:00Z", "db", "critical", 1),
                RollupBucket("2024-05-01T12:01Z", "api", "error", 1),
            ),
        )
        self.assertEqual(
            result.level_counts, (("info", 2), ("warning", 1), ("error", 2), ("critical", 1))
        )
        self.assertEqual(result.service_counts, (("api", 4), ("db", 2)))
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary(
                    "api",
                    "timeout",
                    2,
                    datetime(2024, 5, 1, 12, 0, 59, 999000, tzinfo=timezone.utc),
                    utc(1),
                ),
                ErrorSummary("db", "disk full", 1, utc(0, 20), utc(0, 20)),
            ),
        )

    def test_minute_boundaries(self) -> None:
        stamps = ("2024-05-01T12:00:00Z", "2024-05-01T12:00:59.999999Z", "2024-05-01T12:01:00Z")
        events = parse_jsonl("\n".join(line(timestamp=ts) for ts in stamps))
        self.assertEqual(
            rollup_events(events).buckets,
            (
                RollupBucket("2024-05-01T12:00Z", "api", "info", 2),
                RollupBucket("2024-05-01T12:01Z", "api", "info", 1),
            ),
        )

    def test_order_independent(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup_events(events), rollup_events(reversed(events)))
        self.assertEqual(rollup_events(events), rollup_events(iter(events)))

    def test_top_errors_ranked_and_tie_broken(self) -> None:
        events = [
            LogEvent(utc(0), "error", "b", "x"),
            LogEvent(utc(0), "error", "a", "y"),
            LogEvent(utc(0), "critical", "a", "x"),
            LogEvent(utc(1), "error", "c", "z"),
            LogEvent(utc(2), "error", "c", "z"),
            LogEvent(utc(3), "warning", "c", "z"),
        ]
        result = rollup_events(events)
        self.assertEqual(
            [(s.service, s.message, s.count) for s in result.top_errors],
            [("c", "z", 2), ("a", "x", 1), ("a", "y", 1), ("b", "x", 1)],
        )
        self.assertEqual([s.message for s in rollup_events(events, top_n=2).top_errors], ["z", "x"])

    def test_top_n_boundaries(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup_events(events, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_events(events, top_n=1).top_errors), 1)
        self.assertEqual(len(rollup_events(events, top_n=100).top_errors), 2)

    def test_no_errors(self) -> None:
        result = rollup_jsonl(line(level="debug") + "\n" + line(level="info"))
        self.assertEqual(result.top_errors, ())
        self.assertEqual(result.level_counts, (("debug", 1), ("info", 1)))

    def test_invalid_top_n(self) -> None:
        for value in (-1, 1.5, "3", None, True):
            with self.subTest(value=value):
                with self.assertRaises(LogRollupError) as ctx:
                    rollup_events([], top_n=value)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), "top_n must be a non-negative int")

    def test_invalid_event(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            rollup_events([{"level": "info"}])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "events must contain only LogEvent instances")

    def test_rollup_jsonl_propagates_parse_errors(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup_jsonl(SAMPLE + "\n{}")

    def test_result_is_frozen(self) -> None:
        result = rollup_jsonl(SAMPLE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.total_events = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
