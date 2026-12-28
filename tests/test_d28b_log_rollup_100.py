import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_100 import (
    LEVELS,
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollupError,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def line(ts: str, level: str, service: str, message: str) -> str:
    return json.dumps({"ts": ts, "level": level, "service": service, "message": message})


LINES = [
    line("2026-01-01T12:00:05Z", "info", "api", "request ok"),
    line("2026-01-01T12:00:59Z", "error", "api", "db timeout"),
    line("2026-01-01T12:01:00Z", "ERROR", "worker", "db timeout"),
    line("2026-01-01T12:01:30Z", "warn", "worker", "slow job"),
    "",
    line("2026-01-01T12:01:45Z", "fatal", "api", "out of memory"),
    line("2026-01-01T13:02:10+01:00", "error", "api", "db timeout"),
]


class TestParseJsonl(unittest.TestCase):
    def test_parses_and_normalises_events(self) -> None:
        events = parse_jsonl(LINES)
        self.assertEqual(len(events), 6)
        self.assertEqual(
            events[0],
            LogEvent(datetime(2026, 1, 1, 12, 0, 5, tzinfo=timezone.utc), "INFO", "api", "request ok"),
        )
        self.assertEqual(events[3].level, "WARNING")
        self.assertEqual(events[4].level, "CRITICAL")
        self.assertEqual(events[5].timestamp, datetime(2026, 1, 1, 12, 2, 10, tzinfo=timezone.utc))
        self.assertEqual(events[5].minute, "2026-01-01T12:02Z")

    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(parse_jsonl([]), [])
        self.assertEqual(parse_jsonl(["", "   ", "\n"]), [])

    def test_strips_whitespace_in_fields(self) -> None:
        event = parse_event({"ts": " 2026-01-01T00:00:00z ", "level": " Debug ", "service": " api ", "message": " hi "})
        self.assertEqual((event.level, event.service, event.message), ("DEBUG", "api", "hi"))

    def test_rejects_malformed_lines_with_line_number(self) -> None:
        good = line("2026-01-01T00:00:00Z", "info", "api", "ok")
        bad_lines = [
            "{not json",
            "[1, 2]",
            '"text"',
            json.dumps({"level": "info", "service": "api", "message": "m"}),
            json.dumps({"ts": "2026-01-01T00:00:00Z", "level": "info", "service": "api"}),
            json.dumps({"ts": 1767225600, "level": "info", "service": "api", "message": "m"}),
            line("2026-01-01T00:00:00", "info", "api", "m"),
            line("yesterday", "info", "api", "m"),
            line("2026-13-01T00:00:00Z", "info", "api", "m"),
            line("2026-01-01T00:00:00Z", "trace", "api", "m"),
            line("2026-01-01T00:00:00Z", "", "api", "m"),
            line("2026-01-01T00:00:00Z", "info", "  ", "m"),
            json.dumps({"ts": "2026-01-01T00:00:00Z", "level": None, "service": "api", "message": "m"}),
            json.dumps({"ts": "2026-01-01T00:00:00Z", "level": "info", "service": ["api"], "message": "m"}),
        ]
        for bad in bad_lines:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRollupError, r"^line 2: "):
                    parse_jsonl([good, bad])

    def test_rejects_non_iterable_of_strings(self) -> None:
        for lines in ("{}", b"{}", [b"{}"], [None]):
            with self.subTest(lines=lines), self.assertRaises(LogRollupError):
                parse_jsonl(lines)


class TestRollupEvents(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = rollup_jsonl(LINES)
        self.assertEqual(result.total, 6)
        self.assertEqual(
            result.by_level,
            {"DEBUG": 0, "INFO": 1, "WARNING": 1, "ERROR": 3, "CRITICAL": 1},
        )
        self.assertEqual(list(result.by_level), list(LEVELS))
        self.assertEqual(result.by_service, {"api": 4, "worker": 2})
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2026-01-01T12:00Z", "api", "INFO", 1),
                BucketCount("2026-01-01T12:00Z", "api", "ERROR", 1),
                BucketCount("2026-01-01T12:01Z", "api", "CRITICAL", 1),
                BucketCount("2026-01-01T12:01Z", "worker", "WARNING", 1),
                BucketCount("2026-01-01T12:01Z", "worker", "ERROR", 1),
                BucketCount("2026-01-01T12:02Z", "api", "ERROR", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary(
                    "db timeout", 3, ("api", "worker"), "2026-01-01T12:00:59Z", "2026-01-01T12:02:10Z"
                ),
                ErrorSummary("out of memory", 1, ("api",), "2026-01-01T12:01:45Z", "2026-01-01T12:01:45Z"),
            ),
        )

    def test_same_minute_events_share_a_bucket(self) -> None:
        result = rollup_jsonl(
            [
                line("2026-01-01T00:00:00Z", "info", "api", "a"),
                line("2026-01-01T00:00:59.999Z", "info", "api", "b"),
                line("2026-01-01T00:01:00Z", "info", "api", "c"),
            ]
        )
        self.assertEqual(
            result.buckets,
            (
                BucketCount("2026-01-01T00:00Z", "api", "INFO", 2),
                BucketCount("2026-01-01T00:01Z", "api", "INFO", 1),
            ),
        )

    def test_empty_input(self) -> None:
        result = rollup_events([])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.by_level, dict.fromkeys(LEVELS, 0))
        self.assertEqual(result.by_service, {})
        self.assertEqual(result.buckets, ())
        self.assertEqual(result.top_errors, ())

    def test_output_is_independent_of_input_order(self) -> None:
        events = parse_jsonl(LINES)
        self.assertEqual(rollup_events(events), rollup_events(reversed(events)))

    def test_top_n_limits_and_breaks_ties_by_message(self) -> None:
        lines = [
            line("2026-01-01T00:00:00Z", "error", "api", message)
            for message in ("zeta", "alpha", "beta", "beta")
        ]
        result = rollup_jsonl(lines, top_n=2)
        self.assertEqual([(e.message, e.count) for e in result.top_errors], [("beta", 2), ("alpha", 1)])
        self.assertEqual(rollup_jsonl(lines, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_jsonl(lines, top_n=10).top_errors), 3)

    def test_non_error_levels_are_not_summarised(self) -> None:
        result = rollup_jsonl([line("2026-01-01T00:00:00Z", "warning", "api", "careful")])
        self.assertEqual(result.top_errors, ())

    def test_rejects_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup_events([], top_n=top_n)

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup_events([{"ts": "2026-01-01T00:00:00Z", "level": "info", "service": "api", "message": "m"}])


if __name__ == "__main__":
    unittest.main()
