import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_170 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_event,
    parse_events,
    rollup_events,
)


def line(ts: str, level: str, service: str, message: str = "msg") -> str:
    return json.dumps({"ts": ts, "level": level, "service": service, "message": message})


SAMPLE = [
    line("2024-05-01T10:00:05Z", "INFO", "api", "started"),
    line("2024-05-01T10:00:59Z", "ERROR", "api", "db timeout"),
    line("2024-05-01T10:01:00Z", "ERROR", "worker", "db timeout"),
    line("2024-05-01T10:01:30Z", "CRITICAL", "worker", "disk full"),
    line("2024-05-01T10:01:31Z", "WARNING", "api", "slow request"),
    line("2024-05-01T10:00:10Z", "INFO", "api", "ping"),
]


class TestParseEvent(unittest.TestCase):
    def test_parses_and_normalises_to_utc(self) -> None:
        event = parse_event(line("2024-05-01T12:30:45+02:00", "INFO", "api", "hello"))
        self.assertEqual(
            event,
            LogEvent(datetime(2024, 5, 1, 10, 30, 45, tzinfo=timezone.utc), "INFO", "api", "hello"),
        )
        self.assertEqual(event.minute, "2024-05-01T10:30Z")

    def test_empty_message_allowed(self) -> None:
        self.assertEqual(parse_event(line("2024-05-01T00:00:00Z", "DEBUG", "a", "")).message, "")

    def test_event_is_frozen(self) -> None:
        event = parse_event(line("2024-05-01T00:00:00Z", "DEBUG", "a"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "INFO"  # type: ignore[misc]

    def assert_invalid(self, raw: object, expected: str, line_number: int = 1) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(raw, line_number)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), expected)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_json(self) -> None:
        self.assert_invalid("{not json", "line 3: invalid JSON", line_number=3)

    def test_non_string_line(self) -> None:
        self.assert_invalid(b"{}", "line 1: expected str, got bytes")

    def test_non_object(self) -> None:
        self.assert_invalid("[1, 2]", "line 1: expected a JSON object")

    def test_missing_and_unknown_fields(self) -> None:
        self.assert_invalid('{"ts": "x"}', "line 1: missing field(s) level, message, service")
        record = json.loads(line("2024-05-01T00:00:00Z", "INFO", "a"))
        record["extra"] = 1
        self.assert_invalid(json.dumps(record), "line 1: unknown field(s) extra")

    def test_bad_timestamps(self) -> None:
        self.assert_invalid(
            json.dumps({"ts": 1714557600, "level": "INFO", "service": "a", "message": ""}),
            "line 1: ts must be a string",
        )
        self.assert_invalid(line("yesterday", "INFO", "a"), "line 1: ts is not an ISO-8601 timestamp")
        self.assert_invalid(line("2024-05-01T10:00:00", "INFO", "a"), "line 1: ts must include a UTC offset")

    def test_bad_level(self) -> None:
        expected = "line 1: level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL"
        self.assert_invalid(line("2024-05-01T00:00:00Z", "info", "a"), expected)
        self.assert_invalid(
            json.dumps({"ts": "2024-05-01T00:00:00Z", "level": ["INFO"], "service": "a", "message": ""}),
            expected,
        )

    def test_bad_service(self) -> None:
        expected = "line 1: service must be a non-empty string"
        self.assert_invalid(line("2024-05-01T00:00:00Z", "INFO", "  "), expected)
        self.assert_invalid(
            json.dumps({"ts": "2024-05-01T00:00:00Z", "level": "INFO", "service": 7, "message": ""}),
            expected,
        )

    def test_bad_message(self) -> None:
        self.assert_invalid(
            json.dumps({"ts": "2024-05-01T00:00:00Z", "level": "INFO", "service": "a", "message": None}),
            "line 1: message must be a string",
        )


class TestParseEvents(unittest.TestCase):
    def test_skips_blank_lines_and_reports_real_line_numbers(self) -> None:
        lines = ["", "   \n", "oops"]
        with self.assertRaises(LogRollupError) as ctx:
            parse_events(lines)
        self.assertEqual(str(ctx.exception), "line 3: invalid JSON")

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_events(SAMPLE[0])

    def test_accepts_generator(self) -> None:
        self.assertEqual(len(parse_events(iter(SAMPLE))), len(SAMPLE))


class TestRollup(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(rollup_events([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_events(["", "\n"]), LogRollup(0, (), (), (), ()))

    def test_happy_path(self) -> None:
        result = rollup_events(SAMPLE)
        self.assertEqual(result.total, 6)
        self.assertEqual(
            result.by_level,
            (("INFO", 2), ("WARNING", 1), ("ERROR", 2), ("CRITICAL", 1)),
        )
        self.assertEqual(result.by_service, (("api", 4), ("worker", 2)))
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2024-05-01T10:00Z", "INFO", "api", 2),
                BucketCount("2024-05-01T10:00Z", "ERROR", "api", 1),
                BucketCount("2024-05-01T10:01Z", "WARNING", "api", 1),
                BucketCount("2024-05-01T10:01Z", "ERROR", "worker", 1),
                BucketCount("2024-05-01T10:01Z", "CRITICAL", "worker", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary("db timeout", 2, ("api", "worker")),
                ErrorSummary("disk full", 1, ("worker",)),
            ),
        )

    def test_minute_boundaries_and_offsets(self) -> None:
        result = rollup_events(
            [
                line("2024-12-31T23:59:59.999999Z", "INFO", "a"),
                line("2025-01-01T00:00:00Z", "INFO", "a"),
                line("2025-01-01T01:00:30+01:00", "INFO", "a"),
            ]
        )
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2024-12-31T23:59Z", "INFO", "a", 1),
                BucketCount("2025-01-01T00:00Z", "INFO", "a", 2),
            ),
        )

    def test_order_independent(self) -> None:
        self.assertEqual(rollup_events(SAMPLE), rollup_events(list(reversed(SAMPLE))))

    def test_top_errors_tie_break_by_message(self) -> None:
        lines = [line("2024-05-01T00:00:00Z", "ERROR", "s", m) for m in ("b", "a", "c", "a", "b")]
        result = rollup_events(lines, top_n=2)
        self.assertEqual(
            result.top_errors,
            (ErrorSummary("a", 2, ("s",)), ErrorSummary("b", 2, ("s",))),
        )

    def test_top_n_zero_and_larger_than_available(self) -> None:
        self.assertEqual(rollup_events(SAMPLE, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_events(SAMPLE, top_n=100).top_errors), 2)

    def test_non_error_levels_excluded_from_top_errors(self) -> None:
        lines = [line("2024-05-01T00:00:00Z", level, "s") for level in ("DEBUG", "INFO", "WARNING")]
        self.assertEqual(rollup_events(lines).top_errors, ())

    def test_invalid_top_n(self) -> None:
        for bad in (-1, 1.5, "3", True, None):
            with self.subTest(top_n=bad), self.assertRaises(LogRollupError):
                rollup_events(SAMPLE, top_n=bad)  # type: ignore[arg-type]

    def test_malformed_line_aborts_rollup(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            rollup_events([SAMPLE[0], '{"ts": 1}'])
        self.assertTrue(str(ctx.exception).startswith("line 2: "))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rollup_events([]).total = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
