import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_200 import (
    LEVELS,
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


def record(timestamp: str, level: str, service: str, message: str = "ok") -> dict:
    return {"timestamp": timestamp, "level": level, "service": service, "message": message}


def jsonl(*records: object) -> str:
    return "\n".join(json.dumps(item) for item in records) + "\n"


RECORDS = [
    record("2024-05-01T12:00:05Z", "info", "api", "started"),
    record("2024-05-01T12:00:40Z", "ERROR", "api", "db timeout"),
    record("2024-05-01T12:00:59.999Z", "error", "api", "db timeout"),
    record("2024-05-01T12:01:00Z", "WARNING", "worker", "slow job"),
    record("2024-05-01T14:01:30+02:00", "critical", "worker", "oom"),
    record("2024-05-01T12:02:00Z", "error", "api", "bad request"),
    record("2024-05-01T12:02:10Z", "debug", "worker", "tick"),
]


class TestRollupHappyPath(unittest.TestCase):
    def setUp(self) -> None:
        self.rollup = rollup_jsonl(jsonl(*RECORDS))

    def test_totals_by_level_and_service(self) -> None:
        self.assertIsInstance(self.rollup, LogRollup)
        self.assertEqual(self.rollup.total, 7)
        self.assertEqual(
            self.rollup.by_level,
            {"DEBUG": 1, "INFO": 1, "WARNING": 1, "ERROR": 3, "CRITICAL": 1},
        )
        self.assertEqual(list(self.rollup.by_level), list(LEVELS))
        self.assertEqual(self.rollup.by_service, {"api": 4, "worker": 3})

    def test_minute_buckets_sorted_and_utc(self) -> None:
        self.assertEqual(
            self.rollup.buckets,
            (
                BucketCount("2024-05-01T12:00Z", "api", "INFO", 1),
                BucketCount("2024-05-01T12:00Z", "api", "ERROR", 2),
                BucketCount("2024-05-01T12:01Z", "worker", "WARNING", 1),
                BucketCount("2024-05-01T12:01Z", "worker", "CRITICAL", 1),
                BucketCount("2024-05-01T12:02Z", "api", "ERROR", 1),
                BucketCount("2024-05-01T12:02Z", "worker", "DEBUG", 1),
            ),
        )

    def test_top_errors_ranked(self) -> None:
        self.assertEqual(
            self.rollup.top_errors,
            (
                ErrorSummary("api", "db timeout", 2, "2024-05-01T12:00:40Z", "2024-05-01T12:00:59.999000Z"),
                ErrorSummary("api", "bad request", 1, "2024-05-01T12:02:00Z", "2024-05-01T12:02:00Z"),
                ErrorSummary("worker", "oom", 1, "2024-05-01T12:01:30Z", "2024-05-01T12:01:30Z"),
            ),
        )

    def test_top_n_limits_errors(self) -> None:
        self.assertEqual([e.message for e in rollup_jsonl(jsonl(*RECORDS), top_n=1).top_errors], ["db timeout"])
        self.assertEqual(rollup_jsonl(jsonl(*RECORDS), top_n=0).top_errors, ())
        self.assertEqual(len(rollup_jsonl(jsonl(*RECORDS), top_n=100).top_errors), 3)

    def test_order_independent(self) -> None:
        self.assertEqual(rollup_jsonl(jsonl(*reversed(RECORDS))), self.rollup)

    def test_results_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.rollup.total = 0  # type: ignore[misc]

    def test_same_message_in_different_services_is_separate(self) -> None:
        rollup = rollup_jsonl(
            jsonl(record("2024-01-01T00:00:00Z", "error", "b", "x"), record("2024-01-01T00:00:00Z", "error", "a", "x"))
        )
        self.assertEqual([(e.service, e.count) for e in rollup.top_errors], [("a", 1), ("b", 1)])


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n\n", "   \n\t\n"):
            with self.subTest(text=text):
                rollup = rollup_jsonl(text)
                self.assertEqual(rollup.total, 0)
                self.assertEqual(rollup.by_level, dict.fromkeys(LEVELS, 0))
                self.assertEqual((rollup.by_service, rollup.buckets, rollup.top_errors), ({}, (), ()))
        self.assertEqual(rollup_events([]), rollup_jsonl(""))

    def test_minute_boundaries(self) -> None:
        events = parse_jsonl(
            jsonl(
                record("2024-12-31T23:59:59.999999Z", "info", "api"),
                record("2025-01-01T00:00:00Z", "info", "api"),
            )
        )
        self.assertEqual([e.minute for e in events], ["2024-12-31T23:59Z", "2025-01-01T00:00Z"])

    def test_offset_converted_across_day(self) -> None:
        (event,) = parse_jsonl(jsonl(record("2024-03-01T01:30:00+05:00", "info", "api")))
        self.assertEqual(event.timestamp, datetime(2024, 2, 29, 20, 30, tzinfo=timezone.utc))
        self.assertEqual(event.minute, "2024-02-29T20:30Z")

    def test_blank_lines_crlf_and_extra_fields(self) -> None:
        line = json.dumps({**record("2024-01-01T00:00:00Z", "Info", "  api  ", ""), "trace": 1})
        events = parse_jsonl("\r\n" + line + "\r\n\r\n")
        self.assertEqual(events, [LogEvent(datetime(2024, 1, 1, tzinfo=timezone.utc), "INFO", "api", "")])

    def test_rollup_events_accepts_generator(self) -> None:
        events = parse_jsonl(jsonl(*RECORDS))
        self.assertEqual(rollup_events(e for e in events), rollup_jsonl(jsonl(*RECORDS)))


class TestInvalidInput(unittest.TestCase):
    def assert_line_error(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            rollup_jsonl(text)
        self.assertIn(f"line {line}:", str(ctx.exception))
        self.assertIn(fragment, str(ctx.exception))

    def test_invalid_json_reports_line(self) -> None:
        good = json.dumps(record("2024-01-01T00:00:00Z", "info", "api"))
        self.assert_line_error(good + "\n\n{not json\n", 3, "invalid JSON")

    def test_non_object_lines(self) -> None:
        for raw in ("[]", "1", '"text"', "null"):
            with self.subTest(raw=raw):
                self.assert_line_error(raw, 1, "JSON object")

    def test_bad_fields(self) -> None:
        base = record("2024-01-01T00:00:00Z", "info", "api")
        cases = [
            ({"timestamp": None}, "'timestamp' must be a string"),
            ({"timestamp": 1704067200}, "'timestamp' must be a string"),
            ({"timestamp": "yesterday"}, "not ISO 8601"),
            ({"timestamp": "2024-13-01T00:00:00Z"}, "not ISO 8601"),
            ({"timestamp": "2024-01-01T00:00:00"}, "UTC offset"),
            ({"level": "verbose"}, "'level' must be one of"),
            ({"level": "WARN"}, "'level' must be one of"),
            ({"level": 40}, "'level' must be a string"),
            ({"service": "   "}, "'service' must not be blank"),
            ({"service": ["api"]}, "'service' must be a string"),
            ({"message": None}, "'message' must be a string"),
        ]
        for override, fragment in cases:
            with self.subTest(override=override):
                self.assert_line_error(jsonl({**base, **override}), 1, fragment)

    def test_missing_field(self) -> None:
        for field in ("timestamp", "level", "service", "message"):
            with self.subTest(field=field):
                partial = record("2024-01-01T00:00:00Z", "info", "api")
                del partial[field]
                self.assert_line_error(jsonl(partial), 1, f"'{field}'")

    def test_error_does_not_echo_value(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(record("hunter2", "info", "api"))
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertFalse(str(ctx.exception).startswith("line"))

    def test_non_string_jsonl(self) -> None:
        for value in (None, b"{}", ["{}"]):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_jsonl(value)  # type: ignore[arg-type]

    def test_bad_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup_events([], top_n=top_n)  # type: ignore[arg-type]

    def test_bad_events(self) -> None:
        for events in ("abc", [{"level": "info"}], [None]):
            with self.subTest(events=events), self.assertRaises(LogRollupError):
                rollup_events(events)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRollupError, ValueError))


if __name__ == "__main__":
    unittest.main()
