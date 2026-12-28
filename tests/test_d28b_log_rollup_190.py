import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_190 import (
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    MinuteBucket,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def line(timestamp: str, level: str, service: str, message: str) -> str:
    return json.dumps(
        {"timestamp": timestamp, "level": level, "service": service, "message": message}
    )


SAMPLE = [
    line("2024-05-01T10:00:05Z", "info", "api", "request ok"),
    line("2024-05-01T10:00:59Z", "ERROR", "api", "db timeout"),
    line("2024-05-01T10:01:00Z", "error", "worker", "db timeout"),
    line("2024-05-01T12:01:30+02:00", "WARNING", "worker", "slow job"),
    line("2024-05-01T10:02:00Z", "CRITICAL", "api", "out of memory"),
    line("2024-05-01T09:59:00Z", "Error", "api", "db timeout"),
]


class TestParse(unittest.TestCase):
    def test_parse_event_normalises_fields(self) -> None:
        event = parse_event(
            {"timestamp": "2024-05-01T12:00:00+02:00", "level": " warning ", "service": " api ",
             "message": "hi", "extra": 1}
        )
        self.assertEqual(
            event,
            LogEvent(datetime(2024, 5, 1, 10, tzinfo=timezone.utc), "WARNING", "api", "hi"),
        )
        self.assertEqual(event.minute, "2024-05-01T10:00Z")

    def test_parse_jsonl_skips_blank_lines(self) -> None:
        text = "\n" + SAMPLE[0] + "\n   \n" + SAMPLE[1] + "\n"
        self.assertEqual([e.message for e in parse_jsonl(text)], ["request ok", "db timeout"])

    def test_parse_jsonl_accepts_iterable(self) -> None:
        self.assertEqual(len(parse_jsonl(iter(SAMPLE))), len(SAMPLE))

    def test_empty_input(self) -> None:
        self.assertEqual(parse_jsonl(""), [])
        self.assertEqual(parse_jsonl([]), [])

    def test_event_is_frozen(self) -> None:
        event = parse_jsonl(SAMPLE[:1])[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "DEBUG"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, expected: str) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl(text)
        self.assertEqual(str(ctx.exception), expected)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_json_reports_line_number(self) -> None:
        self.assert_error(SAMPLE[0] + "\n{not json", "line 2: invalid JSON")

    def test_non_object(self) -> None:
        self.assert_error("[1, 2]", "line 1: expected a JSON object")

    def test_missing_field(self) -> None:
        self.assert_error(
            json.dumps({"timestamp": "2024-05-01T10:00:00Z", "level": "INFO", "service": "a"}),
            "line 1: missing field 'message'",
        )

    def test_non_string_field(self) -> None:
        self.assert_error(
            json.dumps({"timestamp": 1714557600, "level": "INFO", "service": "a", "message": "m"}),
            "line 1: field 'timestamp' must be a string",
        )

    def test_empty_field(self) -> None:
        self.assert_error(line("2024-05-01T10:00:00Z", "INFO", "  ", "m"),
                          "line 1: field 'service' must not be empty")

    def test_bad_timestamp(self) -> None:
        self.assert_error(line("yesterday", "INFO", "a", "m"),
                          "line 1: field 'timestamp' is not ISO 8601")

    def test_naive_timestamp(self) -> None:
        self.assert_error(line("2024-05-01T10:00:00", "INFO", "a", "m"),
                          "line 1: field 'timestamp' must include a UTC offset")

    def test_unknown_level(self) -> None:
        self.assert_error(line("2024-05-01T10:00:00Z", "WARN", "a", "m"),
                          "line 1: field 'level' must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL")

    def test_error_does_not_leak_values(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl([line("hunter2", "INFO", "a", "m")])
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_jsonl([SAMPLE[0], b"{}"])  # type: ignore[list-item]

    def test_parse_event_rejects_non_mapping(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(["timestamp"])  # type: ignore[arg-type]

    def test_log_event_validates_direct_construction(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 5, 1), "INFO", "a", "m")
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 5, 1, tzinfo=timezone.utc), "info", "a", "m")


class TestRollup(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = rollup_jsonl(SAMPLE)
        self.assertEqual(result.total, 6)
        self.assertEqual(
            result.by_level, (("INFO", 1), ("WARNING", 1), ("ERROR", 3), ("CRITICAL", 1))
        )
        self.assertEqual(result.by_service, (("api", 4), ("worker", 2)))
        self.assertEqual(
            result.buckets,
            (
                MinuteBucket("2024-05-01T09:59Z", "api", "ERROR", 1),
                MinuteBucket("2024-05-01T10:00Z", "api", "INFO", 1),
                MinuteBucket("2024-05-01T10:00Z", "api", "ERROR", 1),
                MinuteBucket("2024-05-01T10:01Z", "worker", "WARNING", 1),
                MinuteBucket("2024-05-01T10:01Z", "worker", "ERROR", 1),
                MinuteBucket("2024-05-01T10:02Z", "api", "CRITICAL", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary("db timeout", 3, ("api", "worker"), "2024-05-01T09:59:00+00:00"),
                ErrorSummary("out of memory", 1, ("api",), "2024-05-01T10:02:00+00:00"),
            ),
        )

    def test_same_minute_events_are_merged(self) -> None:
        lines = [line(f"2024-05-01T10:00:{s:02d}Z", "INFO", "api", "ok") for s in (0, 30, 59)]
        lines.append(line("2024-05-01T10:01:00Z", "INFO", "api", "ok"))
        self.assertEqual(
            rollup_jsonl(lines).buckets,
            (
                MinuteBucket("2024-05-01T10:00Z", "api", "INFO", 3),
                MinuteBucket("2024-05-01T10:01Z", "api", "INFO", 1),
            ),
        )

    def test_empty_rollup(self) -> None:
        self.assertEqual(rollup_jsonl(""), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_events([]), LogRollup(0, (), (), (), ()))

    def test_no_errors_gives_empty_top_errors(self) -> None:
        result = rollup_jsonl([SAMPLE[0], SAMPLE[3]])
        self.assertEqual(result.top_errors, ())

    def test_top_n_limits_and_ties_break_by_message(self) -> None:
        lines = [line("2024-05-01T10:00:00Z", "ERROR", "api", m) for m in ("b", "a", "c", "a")]
        result = rollup_jsonl(lines, top_n=2)
        self.assertEqual([(e.message, e.count) for e in result.top_errors], [("a", 2), ("b", 1)])

    def test_top_n_zero(self) -> None:
        result = rollup_jsonl(SAMPLE, top_n=0)
        self.assertEqual(result.top_errors, ())
        self.assertEqual(result.total, 6)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(rollup_jsonl(SAMPLE), rollup_jsonl(list(reversed(SAMPLE))))

    def test_result_is_frozen(self) -> None:
        result = rollup_jsonl(SAMPLE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.total = 0  # type: ignore[misc]

    def test_invalid_top_n(self) -> None:
        for bad in (-1, True, 1.5, "3"):
            with self.subTest(top_n=bad), self.assertRaises(LogRollupError):
                rollup_events([], top_n=bad)  # type: ignore[arg-type]

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup_events([{"level": "INFO"}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
