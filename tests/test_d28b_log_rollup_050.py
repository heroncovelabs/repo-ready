import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_050 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_event,
    rollup_events,
    rollup_jsonl,
)


def line(timestamp: str, level: str, service: str, message: str, **extra: object) -> str:
    record = {"timestamp": timestamp, "level": level, "service": service, "message": message}
    return json.dumps({**record, **extra})


def utc(minute: int, second: int = 0) -> datetime:
    return datetime(2024, 5, 1, 12, minute, second, tzinfo=timezone.utc)


SAMPLE = [
    line("2024-05-01T12:00:05Z", "info", "api", "started"),
    line("2024-05-01T12:00:40Z", "ERROR", "api", "db timeout"),
    line("2024-05-01T12:00:59.999Z", "error", "api", "db timeout"),
    line("2024-05-01T12:01:00Z", "WARNING", "worker", "slow job"),
    line("2024-05-01T12:01:30Z", "CRITICAL", "worker", "out of memory"),
    line("2024-05-01T14:02:10+02:00", "ERROR", "api", "db timeout"),
    line("2024-05-01T12:02:15Z", "DEBUG", "api", "tick"),
]


class TestParseEvent(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        event = parse_event(line("2024-05-01T14:03:07+02:00", " warning ", " api ", "msg", extra=1))
        self.assertEqual(event, LogEvent(utc(3, 7), "WARNING", "api", "msg"))
        self.assertEqual(event.minute, "2024-05-01T12:03Z")

    def test_event_is_frozen(self) -> None:
        event = parse_event(line("2024-05-01T12:00:00Z", "INFO", "api", "x"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "ERROR"  # type: ignore[misc]

    def test_invalid_lines(self) -> None:
        cases = {
            "{not json": "line 3: invalid JSON",
            "[1, 2]": "line 3: expected a JSON object",
            json.dumps({"level": "INFO", "service": "a", "message": "m"}): (
                "line 3: field 'timestamp' must be a non-empty string"
            ),
            line("2024-05-01T12:00:00Z", "INFO", "", "m"): (
                "line 3: field 'service' must be a non-empty string"
            ),
            line("2024-05-01T12:00:00Z", "INFO", "a", "   "): (
                "line 3: field 'message' must be a non-empty string"
            ),
            json.dumps({"timestamp": 1714564800, "level": "INFO", "service": "a", "message": "m"}): (
                "line 3: field 'timestamp' must be a non-empty string"
            ),
            line("2024-05-01T12:00:00Z", "FATAL", "a", "m"): "line 3: unknown level",
            line("yesterday", "INFO", "a", "m"): "line 3: invalid ISO-8601 timestamp",
            line("2024-05-01T12:00:00", "INFO", "a", "m"): (
                "line 3: timestamp must include a UTC offset"
            ),
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(LogRollupError) as ctx:
                    parse_event(text, 3)
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_line(self) -> None:
        with self.assertRaisesRegex(LogRollupError, r"^line 1: expected str, got bytes$"):
            parse_event(b"{}")  # type: ignore[arg-type]

    def test_error_does_not_leak_contents(self) -> None:
        secret = line("2024-05-01T12:00:00Z", "BOGUS", "api", "password=hunter2")
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(secret)
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertNotIn("BOGUS", str(ctx.exception))


class TestRollupJsonl(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = rollup_jsonl(SAMPLE)
        self.assertEqual(result.total, 7)
        self.assertEqual(
            result.by_level,
            (("DEBUG", 1), ("INFO", 1), ("WARNING", 1), ("ERROR", 3), ("CRITICAL", 1)),
        )
        self.assertEqual(result.by_service, (("api", 5), ("worker", 2)))
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2024-05-01T12:00Z", "api", "INFO", 1),
                BucketCount("2024-05-01T12:00Z", "api", "ERROR", 2),
                BucketCount("2024-05-01T12:01Z", "worker", "WARNING", 1),
                BucketCount("2024-05-01T12:01Z", "worker", "CRITICAL", 1),
                BucketCount("2024-05-01T12:02Z", "api", "DEBUG", 1),
                BucketCount("2024-05-01T12:02Z", "api", "ERROR", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary("api", "db timeout", 3, utc(0, 40), utc(2, 10)),
                ErrorSummary("worker", "out of memory", 1, utc(1, 30), utc(1, 30)),
            ),
        )

    def test_empty_and_blank_input(self) -> None:
        empty = LogRollup(0, (), (), (), ())
        self.assertEqual(rollup_jsonl([]), empty)
        self.assertEqual(rollup_jsonl(["", "   ", "\n"]), empty)

    def test_blank_lines_keep_line_numbers(self) -> None:
        with self.assertRaisesRegex(LogRollupError, r"^line 3: invalid JSON$"):
            rollup_jsonl([SAMPLE[0], "", "oops"])

    def test_order_independent(self) -> None:
        self.assertEqual(rollup_jsonl(SAMPLE), rollup_jsonl(reversed(SAMPLE)))

    def test_accepts_generator(self) -> None:
        self.assertEqual(rollup_jsonl(iter(SAMPLE)).total, 7)

    def test_minute_boundaries(self) -> None:
        result = rollup_jsonl(
            [
                line("2024-12-31T23:59:59.999999Z", "INFO", "a", "m"),
                line("2025-01-01T00:00:00Z", "INFO", "a", "m"),
            ]
        )
        self.assertEqual(
            [bucket.minute for bucket in result.buckets],
            ["2024-12-31T23:59Z", "2025-01-01T00:00Z"],
        )

    def test_top_n_limits_and_tie_order(self) -> None:
        lines = [
            line("2024-05-01T12:00:00Z", "ERROR", "b", "x"),
            line("2024-05-01T12:00:00Z", "ERROR", "a", "y"),
            line("2024-05-01T12:00:00Z", "ERROR", "a", "x"),
            line("2024-05-01T12:00:00Z", "ERROR", "c", "z"),
            line("2024-05-01T12:00:01Z", "ERROR", "c", "z"),
        ]
        keys = [(e.service, e.message, e.count) for e in rollup_jsonl(lines, top_n=3).top_errors]
        self.assertEqual(keys, [("c", "z", 2), ("a", "x", 1), ("a", "y", 1)])
        self.assertEqual(rollup_jsonl(lines, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_jsonl(lines, top_n=100).top_errors), 4)

    def test_non_error_levels_excluded_from_top_errors(self) -> None:
        result = rollup_jsonl([line("2024-05-01T12:00:00Z", "WARNING", "a", "m")])
        self.assertEqual(result.top_errors, ())

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rollup_jsonl([]).total = 1  # type: ignore[misc]

    def test_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3"):
            with self.subTest(top_n=top_n):
                with self.assertRaisesRegex(LogRollupError, "top_n must be a non-negative integer"):
                    rollup_jsonl(SAMPLE, top_n=top_n)  # type: ignore[arg-type]

    def test_rejects_single_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "not a single string"):
            rollup_jsonl("\n".join(SAMPLE))

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaisesRegex(LogRollupError, r"^line 2: expected str, got NoneType$"):
            rollup_jsonl([SAMPLE[0], None])  # type: ignore[list-item]


class TestRollupEvents(unittest.TestCase):
    def test_matches_jsonl_rollup(self) -> None:
        events = [parse_event(text) for text in SAMPLE]
        self.assertEqual(rollup_events(events), rollup_jsonl(SAMPLE))

    def test_rejects_non_events(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "expected LogEvent, got dict"):
            rollup_events([{"level": "INFO"}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
