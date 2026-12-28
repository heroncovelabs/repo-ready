import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_060 import (
    DEFAULT_TOP_N,
    ErrorSummary,
    LogEvent,
    LogRollupError,
    RollupBucket,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def utc(hour: int, minute: int, second: int = 0, microsecond: int = 0) -> datetime:
    return datetime(2026, 1, 2, hour, minute, second, microsecond, tzinfo=timezone.utc)


def line(timestamp: str, level: str, service: str, message: str, **extra: object) -> str:
    record = {"timestamp": timestamp, "level": level, "service": service, "message": message, **extra}
    return json.dumps(record)


SAMPLE = "\n".join(
    [
        line("2026-01-02T10:00:05Z", "info", "api", "started"),
        line("2026-01-02T10:00:59.999Z", "ERROR", "api", "db timeout"),
        "",
        line("2026-01-02T10:01:00Z", "ERROR", "api", "db timeout", request_id="r1"),
        line("2026-01-02T12:01:30+02:00", "CRITICAL", "worker", "out of memory"),
        line("2026-01-02T10:01:45Z", "warning", "worker", "slow job"),
        "   ",
        line("2026-01-02T10:00:10Z", "Debug", " api ", "cache miss"),
    ]
)


class TestParseEvent(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        event = parse_event(
            {"timestamp": "2026-01-02T12:00:00+02:00", "level": " warning ", "service": " api ", "message": "m"}
        )
        self.assertEqual(event, LogEvent(timestamp=utc(10, 0), level="WARNING", service="api", message="m"))

    def test_ignores_extra_keys_and_allows_empty_message(self) -> None:
        event = parse_event(
            {"timestamp": "2026-01-02T10:00:00Z", "level": "INFO", "service": "a", "message": "", "x": 1}
        )
        self.assertEqual(event.message, "")

    def test_rejects_invalid_records(self) -> None:
        good = {"timestamp": "2026-01-02T10:00:00Z", "level": "INFO", "service": "api", "message": "ok"}
        cases = [
            {**good, "timestamp": "2026-01-02T10:00:00"},
            {**good, "timestamp": "yesterday"},
            {**good, "timestamp": 1767348000},
            {**good, "level": "WARN"},
            {**good, "level": None},
            {**good, "service": "  "},
            {**good, "service": 7},
            {**good, "message": None},
            {key: value for key, value in good.items() if key != "service"},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRollupError):
                parse_event(record)

    def test_rejects_non_mapping(self) -> None:
        for record in ([], "x", None, 3):
            with self.subTest(record=record), self.assertRaises(LogRollupError):
                parse_event(record)  # type: ignore[arg-type]

    def test_missing_keys_are_listed(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "missing keys: level, message"):
            parse_event({"timestamp": "2026-01-02T10:00:00Z", "service": "api"})


class TestParseJsonl(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(parse_jsonl(""), [])
        self.assertEqual(parse_jsonl("\n  \n\t\n"), [])

    def test_preserves_input_order_and_skips_blank_lines(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual([event.message for event in events][:3], ["started", "db timeout", "db timeout"])
        self.assertEqual(len(events), 6)

    def test_crlf_lines(self) -> None:
        text = line("2026-01-02T10:00:00Z", "INFO", "a", "x") + "\r\n" + line("2026-01-02T10:00:00Z", "INFO", "b", "y")
        self.assertEqual([event.service for event in parse_jsonl(text)], ["a", "b"])

    def test_errors_report_line_number(self) -> None:
        good = line("2026-01-02T10:00:00Z", "INFO", "api", "ok")
        cases = {
            "line 3: invalid JSON": f"{good}\n\n{{not json",
            "line 2: log record must be a JSON object": f"{good}\n[1, 2]",
            "line 1: unknown level": line("2026-01-02T10:00:00Z", "TRACE", "api", "x"),
        }
        for pattern, text in cases.items():
            with self.subTest(pattern=pattern), self.assertRaisesRegex(LogRollupError, pattern):
                parse_jsonl(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_jsonl(b"{}")  # type: ignore[arg-type]


class TestRollupEvents(unittest.TestCase):
    def test_happy_path(self) -> None:
        rollup = rollup_jsonl(SAMPLE)
        self.assertEqual(rollup.total_events, 6)
        self.assertEqual(
            list(rollup.level_counts.items()),
            [("DEBUG", 1), ("INFO", 1), ("WARNING", 1), ("ERROR", 2), ("CRITICAL", 1)],
        )
        self.assertEqual(list(rollup.service_counts.items()), [("api", 4), ("worker", 2)])
        self.assertEqual(
            rollup.buckets,
            (
                RollupBucket(minute=utc(10, 0), level="DEBUG", service="api", count=1),
                RollupBucket(minute=utc(10, 0), level="INFO", service="api", count=1),
                RollupBucket(minute=utc(10, 0), level="ERROR", service="api", count=1),
                RollupBucket(minute=utc(10, 1), level="WARNING", service="worker", count=1),
                RollupBucket(minute=utc(10, 1), level="ERROR", service="api", count=1),
                RollupBucket(minute=utc(10, 1), level="CRITICAL", service="worker", count=1),
            ),
        )
        self.assertEqual(
            rollup.top_errors,
            (
                ErrorSummary(
                    service="api",
                    message="db timeout",
                    count=2,
                    first_seen=utc(10, 0, 59, 999000),
                    last_seen=utc(10, 1),
                ),
                ErrorSummary(
                    service="worker",
                    message="out of memory",
                    count=1,
                    first_seen=utc(10, 1, 30),
                    last_seen=utc(10, 1, 30),
                ),
            ),
        )

    def test_empty_input(self) -> None:
        for rollup in (rollup_events([]), rollup_jsonl("")):
            with self.subTest(rollup=rollup):
                self.assertEqual(rollup.total_events, 0)
                self.assertEqual(rollup.level_counts, {})
                self.assertEqual(rollup.service_counts, {})
                self.assertEqual(rollup.buckets, ())
                self.assertEqual(rollup.top_errors, ())

    def test_minute_boundaries(self) -> None:
        events = parse_jsonl(
            "\n".join(
                [
                    line("2026-01-02T10:59:59.999999Z", "INFO", "a", "x"),
                    line("2026-01-02T11:00:00Z", "INFO", "a", "x"),
                    line("2026-01-02T11:00:59Z", "INFO", "a", "x"),
                ]
            )
        )
        rollup = rollup_events(events)
        self.assertEqual([(b.minute, b.count) for b in rollup.buckets], [(utc(10, 59), 1), (utc(11, 0), 2)])

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup_events(events), rollup_events(reversed(events)))
        self.assertEqual(rollup_jsonl(SAMPLE), rollup_jsonl(SAMPLE))

    def test_top_errors_tie_break_and_limit(self) -> None:
        events = [
            LogEvent(utc(9, 0), "ERROR", service, message)
            for service, message in [("b", "z"), ("a", "y"), ("a", "x"), ("b", "z"), ("c", "w"), ("c", "w")]
        ]
        rollup = rollup_events(events, top_n=3)
        self.assertEqual(
            [(e.service, e.message, e.count) for e in rollup.top_errors],
            [("b", "z", 2), ("c", "w", 2), ("a", "x", 1)],
        )
        self.assertEqual(rollup_events(events, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_events(events, top_n=100).top_errors), 4)

    def test_same_message_different_services_are_separate(self) -> None:
        events = [LogEvent(utc(9, 0), "ERROR", "a", "boom"), LogEvent(utc(9, 0), "CRITICAL", "b", "boom")]
        self.assertEqual([e.service for e in rollup_events(events).top_errors], ["a", "b"])

    def test_non_error_levels_excluded_from_top_errors(self) -> None:
        events = [LogEvent(utc(9, 0), level, "a", "m") for level in ("DEBUG", "INFO", "WARNING")]
        self.assertEqual(rollup_events(events).top_errors, ())

    def test_default_top_n(self) -> None:
        events = [LogEvent(utc(9, 0), "ERROR", "svc", f"m{i}") for i in range(DEFAULT_TOP_N + 2)]
        self.assertEqual(len(rollup_events(events).top_errors), DEFAULT_TOP_N)

    def test_accepts_generator(self) -> None:
        rollup = rollup_events(event for event in parse_jsonl(SAMPLE))
        self.assertEqual(rollup.total_events, 6)

    def test_rejects_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup_events([], top_n=top_n)  # type: ignore[arg-type]

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup_events([{"timestamp": "2026-01-02T10:00:00Z"}])  # type: ignore[list-item]

    def test_rollup_jsonl_propagates_parse_errors(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 1"):
            rollup_jsonl("{}")


if __name__ == "__main__":
    unittest.main()
