import dataclasses
import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_110 import (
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


def line(
    ts: str = "2026-03-01T12:00:05+00:00",
    level: str = "INFO",
    service: str = "api",
    message: str = "ok",
    **extra: object,
) -> str:
    return json.dumps({"ts": ts, "level": level, "service": service, "message": message, **extra})


class TestParseEvent(unittest.TestCase):
    def test_valid_line(self) -> None:
        event = parse_event(line(level="warning", service=" db ", request_id=7))
        self.assertEqual(
            event,
            LogEvent(datetime(2026, 3, 1, 12, 0, 5, tzinfo=timezone.utc), "WARNING", "db", "ok"),
        )

    def test_offset_converted_to_utc(self) -> None:
        event = parse_event(line(ts="2026-03-01T14:30:00+02:00"))
        self.assertEqual(event.timestamp, datetime(2026, 3, 1, 12, 30, tzinfo=timezone.utc))

    def test_zulu_suffix(self) -> None:
        event = parse_event(line(ts="2026-03-01T12:30:00Z"))
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)

    def test_event_is_frozen(self) -> None:
        event = parse_event(line())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            event.level = "ERROR"  # type: ignore[misc]

    def assert_invalid(self, text: str, expected: str, line_number: int = 1) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(text, line_number)
        self.assertEqual(str(ctx.exception), expected)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_json(self) -> None:
        self.assert_invalid("{not json", "line 3: not valid JSON", line_number=3)

    def test_non_object(self) -> None:
        self.assert_invalid("[1, 2]", "line 1: expected a JSON object")

    def test_missing_fields(self) -> None:
        for field in ("ts", "level", "service", "message"):
            record = json.loads(line())
            del record[field]
            with self.subTest(field=field):
                self.assert_invalid(json.dumps(record), f"line 1: missing field '{field}'")

    def test_wrong_field_types(self) -> None:
        for field, value in (("ts", 1700000000), ("level", None), ("service", ["api"]), ("message", True)):
            record = json.loads(line())
            record[field] = value
            with self.subTest(field=field):
                self.assert_invalid(json.dumps(record), f"line 1: field '{field}' must be a string")

    def test_unknown_level(self) -> None:
        self.assert_invalid(line(level="TRACE"), "line 1: unknown level")

    def test_blank_service(self) -> None:
        self.assert_invalid(line(service="   "), "line 1: 'service' must not be empty")

    def test_bad_timestamp(self) -> None:
        self.assert_invalid(line(ts="yesterday"), "line 1: 'ts' is not an ISO 8601 timestamp")

    def test_naive_timestamp(self) -> None:
        self.assert_invalid(line(ts="2026-03-01T12:00:00"), "line 1: 'ts' must include a UTC offset")

    def test_error_does_not_leak_contents(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(line(level="password=hunter2"))
        self.assertNotIn("hunter2", str(ctx.exception))


class TestParseJsonl(unittest.TestCase):
    def test_skips_blank_lines_and_numbers_from_one(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl([line(), "", "   \n", "oops"])
        self.assertEqual(str(ctx.exception), "line 4: not valid JSON")

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_jsonl(line())

    def test_rejects_non_string_line(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_jsonl([line(), b"{}"])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "line 2: expected a string")


class TestRollup(unittest.TestCase):
    def sample_lines(self) -> list[str]:
        return [
            line(ts="2026-03-01T12:00:59Z", level="ERROR", service="api", message="timeout"),
            line(ts="2026-03-01T12:00:00Z", level="INFO", service="api"),
            line(ts="2026-03-01T12:01:00Z", level="ERROR", service="api", message="timeout"),
            line(ts="2026-03-01T12:00:30Z", level="DEBUG", service="worker"),
            line(ts="2026-03-01T12:00:10Z", level="CRITICAL", service="worker", message="oom"),
            line(ts="2026-03-01T13:00:10+01:00", level="ERROR", service="api", message="bad gateway"),
            line(ts="2026-03-01T12:00:15Z", level="WARNING", service="api", message="slow"),
        ]

    def test_happy_path(self) -> None:
        rollup = rollup_jsonl(self.sample_lines())
        self.assertEqual(rollup.total_events, 7)
        self.assertEqual(
            rollup.buckets,
            (
                BucketCount("2026-03-01T12:00Z", "api", "INFO", 1),
                BucketCount("2026-03-01T12:00Z", "api", "WARNING", 1),
                BucketCount("2026-03-01T12:00Z", "api", "ERROR", 2),
                BucketCount("2026-03-01T12:00Z", "worker", "DEBUG", 1),
                BucketCount("2026-03-01T12:00Z", "worker", "CRITICAL", 1),
                BucketCount("2026-03-01T12:01Z", "api", "ERROR", 1),
            ),
        )
        self.assertEqual(
            rollup.level_totals,
            (("DEBUG", 1), ("INFO", 1), ("WARNING", 1), ("ERROR", 3), ("CRITICAL", 1)),
        )
        self.assertEqual(rollup.service_totals, (("api", 5), ("worker", 2)))
        self.assertEqual(
            rollup.top_errors,
            (
                ErrorSummary("api", "timeout", 2),
                ErrorSummary("api", "bad gateway", 1),
                ErrorSummary("worker", "oom", 1),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(rollup_jsonl([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_jsonl(["", "\n"]), LogRollup(0, (), (), (), ()))

    def test_minute_boundaries(self) -> None:
        rollup = rollup_jsonl(
            [
                line(ts="2026-12-31T23:59:59.999999Z"),
                line(ts="2027-01-01T00:00:00Z"),
            ]
        )
        self.assertEqual([b.minute for b in rollup.buckets], ["2026-12-31T23:59Z", "2027-01-01T00:00Z"])

    def test_top_n_limits(self) -> None:
        lines = self.sample_lines()
        self.assertEqual(rollup_jsonl(lines, top_n=0).top_errors, ())
        self.assertEqual(rollup_jsonl(lines, top_n=1).top_errors, (ErrorSummary("api", "timeout", 2),))
        self.assertEqual(len(rollup_jsonl(lines, top_n=100).top_errors), 3)

    def test_invalid_top_n(self) -> None:
        for bad in (-1, True, 1.5, "3"):
            with self.subTest(top_n=bad):
                with self.assertRaises(LogRollupError):
                    rollup_jsonl([], top_n=bad)  # type: ignore[arg-type]

    def test_order_independent(self) -> None:
        lines = self.sample_lines()
        self.assertEqual(rollup_jsonl(lines), rollup_jsonl(list(reversed(lines))))

    def test_rollup_events_validates_events(self) -> None:
        naive = LogEvent(datetime(2026, 3, 1, 12, 0), "INFO", "api", "ok")
        unknown = LogEvent(datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc), "TRACE", "api", "ok")
        for bad in (naive, unknown, {"level": "INFO"}):
            with self.subTest(event=bad):
                with self.assertRaises(LogRollupError):
                    rollup_events([bad])  # type: ignore[list-item]

    def test_result_is_frozen(self) -> None:
        rollup = rollup_jsonl([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rollup.total_events = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
