import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_030 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def line(timestamp="2026-01-02T03:04:05Z", level="INFO", service="api", message="ok", **extra):
    record = {"timestamp": timestamp, "level": level, "service": service, "message": message}
    record.update(extra)
    return json.dumps(record)


class TestParseEvent(unittest.TestCase):
    def test_valid_record(self) -> None:
        event = parse_event(
            {"timestamp": "2026-01-02T03:04:05Z", "level": "error", "service": "db", "message": "x"}
        )
        self.assertEqual(
            event,
            LogEvent(datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "ERROR", "db", "x"),
        )
        self.assertEqual(event.minute, "2026-01-02T03:04Z")

    def test_offset_is_converted_to_utc(self) -> None:
        event = parse_event(
            {"timestamp": "2026-01-02T00:30:00+01:00", "level": "INFO", "service": "a", "message": ""}
        )
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)
        self.assertEqual(event.minute, "2026-01-01T23:30Z")

    def test_extra_keys_ignored(self) -> None:
        event = parse_jsonl([line(trace_id="abc")])[0]
        self.assertEqual(event.service, "api")

    def test_event_is_frozen(self) -> None:
        event = parse_jsonl([line()])[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "DEBUG"  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        base = {"timestamp": "2026-01-02T03:04:05Z", "level": "INFO", "service": "a", "message": "m"}
        cases = [
            ({"timestamp": None}, "field 'timestamp' must be a string"),
            ({"timestamp": 1700000000}, "field 'timestamp' must be a string"),
            ({"timestamp": "yesterday"}, "field 'timestamp' is not ISO 8601"),
            ({"timestamp": "2026-01-02T03:04:05"}, "field 'timestamp' must include a UTC offset"),
            ({"level": "TRACE"}, "field 'level' must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL"),
            ({"level": 40}, "field 'level' must be a string"),
            ({"service": ""}, "field 'service' must not be empty"),
            ({"service": "   "}, "field 'service' must not be empty"),
            ({"service": ["a"]}, "field 'service' must be a string"),
            ({"message": {"k": 1}}, "field 'message' must be a string"),
        ]
        for override, expected in cases:
            with self.subTest(override=override):
                with self.assertRaises(LogRollupError) as ctx:
                    parse_event({**base, **override})
                self.assertEqual(str(ctx.exception), expected)

    def test_missing_fields(self) -> None:
        base = {"timestamp": "2026-01-02T03:04:05Z", "level": "INFO", "service": "a", "message": "m"}
        for key in base:
            with self.subTest(key=key):
                record = {k: v for k, v in base.items() if k != key}
                with self.assertRaisesRegex(LogRollupError, f"^missing field '{key}'$"):
                    parse_event(record)

    def test_non_mapping_record(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "must be a JSON object"):
            parse_event(["not", "a", "dict"])  # type: ignore[arg-type]


class TestParseJsonl(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_jsonl([]), [])

    def test_blank_lines_skipped(self) -> None:
        events = parse_jsonl(["", "   \n", line(), "\t"])
        self.assertEqual(len(events), 1)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl([line(), "", line(level="LOUD")])
        self.assertTrue(str(ctx.exception).startswith("line 3: field 'level'"))

    def test_invalid_json_does_not_leak_contents(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl(["{password=hunter2"])
        self.assertEqual(str(ctx.exception), "line 1: invalid JSON")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_object_json(self) -> None:
        for raw in ("[1, 2]", "42", '"text"', "null"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(LogRollupError, "^line 1: record must be a JSON object$"):
                    parse_jsonl([raw])

    def test_rejects_single_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "not a single string"):
            parse_jsonl(line())

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "^line 2: must be a string$"):
            parse_jsonl([line(), b"{}"])  # type: ignore[list-item]


class TestRollup(unittest.TestCase):
    def sample(self) -> list[str]:
        return [
            line("2026-01-02T03:04:59Z", "ERROR", "db", "timeout"),
            line("2026-01-02T03:04:00Z", "INFO", "api", "ok"),
            line("2026-01-02T03:05:00Z", "ERROR", "db", "timeout"),
            line("2026-01-02T03:04:30Z", "warning", "api", "slow"),
            line("2026-01-02T03:04:10Z", "CRITICAL", "api", "down"),
            line("2026-01-02T03:04:20Z", "INFO", "api", "ok"),
            line("2026-01-02T03:05:01Z", "debug", "worker", "tick"),
        ]

    def test_happy_path(self) -> None:
        result = rollup_jsonl(self.sample())
        self.assertEqual(result.total, 7)
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2026-01-02T03:04Z", "INFO", "api", 2),
                BucketCount("2026-01-02T03:04Z", "WARNING", "api", 1),
                BucketCount("2026-01-02T03:04Z", "ERROR", "db", 1),
                BucketCount("2026-01-02T03:04Z", "CRITICAL", "api", 1),
                BucketCount("2026-01-02T03:05Z", "DEBUG", "worker", 1),
                BucketCount("2026-01-02T03:05Z", "ERROR", "db", 1),
            ),
        )
        self.assertEqual(
            result.by_level,
            (("DEBUG", 1), ("INFO", 2), ("WARNING", 1), ("ERROR", 2), ("CRITICAL", 1)),
        )
        self.assertEqual(result.by_service, (("api", 4), ("db", 2), ("worker", 1)))
        self.assertEqual(
            result.top_errors,
            (ErrorSummary("db", "timeout", 2), ErrorSummary("api", "down", 1)),
        )

    def test_empty_rollup(self) -> None:
        self.assertEqual(rollup_jsonl([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_events([]), LogRollup(0, (), (), (), ()))

    def test_order_independent(self) -> None:
        lines = self.sample()
        self.assertEqual(rollup_jsonl(lines), rollup_jsonl(list(reversed(lines))))

    def test_minute_boundaries(self) -> None:
        result = rollup_jsonl(
            [
                line("2026-12-31T23:59:59.999999Z"),
                line("2027-01-01T00:00:00Z"),
                line("2027-01-01T00:00:59+00:00"),
            ]
        )
        self.assertEqual(
            [(b.minute, b.count) for b in result.buckets],
            [("2026-12-31T23:59Z", 1), ("2027-01-01T00:00Z", 2)],
        )

    def test_top_errors_ties_and_limit(self) -> None:
        lines = [
            line(level="ERROR", service="b", message="m"),
            line(level="ERROR", service="a", message="z"),
            line(level="ERROR", service="a", message="y"),
            line(level="CRITICAL", service="c", message="x"),
            line(level="CRITICAL", service="c", message="x"),
            line(level="WARNING", service="a", message="ignored"),
        ]
        result = rollup_jsonl(lines, top_n=3)
        self.assertEqual(
            result.top_errors,
            (ErrorSummary("c", "x", 2), ErrorSummary("a", "y", 1), ErrorSummary("a", "z", 1)),
        )
        self.assertEqual(rollup_jsonl(lines, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_jsonl(lines, top_n=100).top_errors), 4)

    def test_no_errors_means_no_summaries(self) -> None:
        result = rollup_jsonl([line(level="INFO"), line(level="DEBUG")])
        self.assertEqual(result.top_errors, ())

    def test_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n):
                with self.assertRaisesRegex(LogRollupError, "top_n must be a non-negative integer"):
                    rollup_events([], top_n=top_n)  # type: ignore[arg-type]

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "events must be LogEvent instances"):
            rollup_events([{"level": "INFO"}])  # type: ignore[list-item]

    def test_accepts_generator(self) -> None:
        events = (event for event in parse_jsonl(self.sample()))
        self.assertEqual(rollup_events(events).total, 7)

    def test_result_is_frozen(self) -> None:
        result = rollup_jsonl([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.total = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
