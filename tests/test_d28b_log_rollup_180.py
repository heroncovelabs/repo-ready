import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_180 import (
    DEFAULT_TOP_N,
    LEVELS,
    ErrorSummary,
    LogEvent,
    LogRollupError,
    RollupBucket,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def line(timestamp: str, level: str, service: str, message: str = "ok") -> str:
    return json.dumps({"timestamp": timestamp, "level": level, "service": service, "message": message})


def utc(minute: int, second: int = 0) -> datetime:
    return datetime(2024, 5, 1, 12, minute, second, tzinfo=timezone.utc)


SAMPLE = "\n".join(
    [
        line("2024-05-01T12:00:05Z", "info", "api"),
        line("2024-05-01T12:00:59.999Z", "ERROR", "api", "db timeout"),
        line("2024-05-01T12:00:30Z", "WARNING", "worker"),
        line("2024-05-01T12:01:00Z", "ERROR", "api", "db timeout"),
        line("2024-05-01T14:01:10+02:00", "CRITICAL", "worker", "oom"),
        "",
        line("2024-05-01T12:01:20Z", "INFO", "api"),
    ]
)


class TestParseEvent(unittest.TestCase):
    def test_normalises_level_and_timezone(self) -> None:
        event = parse_event(
            {"timestamp": "2024-05-01T14:34:56+02:00", "level": "warning", "service": "api", "message": "slow"}
        )
        self.assertEqual(event, LogEvent(utc(34, 56), "WARNING", "api", "slow"))
        self.assertEqual(event.minute, "2024-05-01T12:34Z")

    def test_extra_keys_are_ignored(self) -> None:
        record = {"timestamp": "2024-05-01T12:00:00Z", "level": "INFO", "service": "a", "message": "", "x": 1}
        self.assertEqual(parse_event(record).message, "")

    def test_rejects_invalid_records(self) -> None:
        base = {"timestamp": "2024-05-01T12:00:00Z", "level": "INFO", "service": "api", "message": "m"}
        cases = [
            {"timestamp": "2024-05-01T12:00:00"},
            {"timestamp": "yesterday"},
            {"timestamp": ""},
            {"timestamp": 1714564800},
            {"level": "TRACE"},
            {"level": "WARN"},
            {"level": None},
            {"service": ""},
            {"service": " api"},
            {"service": 7},
            {"message": None},
        ]
        for override in cases:
            with self.subTest(override=override), self.assertRaises(LogRollupError):
                parse_event({**base, **override})
        for key in base:
            record = {k: v for k, v in base.items() if k != key}
            with self.subTest(missing=key), self.assertRaisesRegex(LogRollupError, key):
                parse_event(record)
        with self.assertRaises(LogRollupError):
            parse_event(["not", "a", "mapping"])


class TestParseJsonl(unittest.TestCase):
    def test_skips_blank_lines_and_handles_crlf(self) -> None:
        text = "\r\n" + line("2024-05-01T12:00:00Z", "INFO", "api") + "\r\n   \r\n"
        self.assertEqual(len(parse_jsonl(text)), 1)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_jsonl(""), [])
        self.assertEqual(parse_jsonl("\n\n"), [])

    def test_errors_report_line_number(self) -> None:
        good = line("2024-05-01T12:00:00Z", "INFO", "api")
        with self.assertRaisesRegex(LogRollupError, r"^line 2: invalid JSON"):
            parse_jsonl(good + "\n{not json")
        with self.assertRaisesRegex(LogRollupError, r"^line 3: log record must be a JSON object"):
            parse_jsonl(good + "\n\n[1, 2]")
        with self.assertRaisesRegex(LogRollupError, r"^line 1: unknown level"):
            parse_jsonl(line("2024-05-01T12:00:00Z", "LOUD", "api"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_jsonl(b"{}")


class TestRollup(unittest.TestCase):
    def test_happy_path(self) -> None:
        rollup = rollup_jsonl(SAMPLE)
        self.assertEqual(rollup.total, 6)
        self.assertEqual(
            rollup.buckets,
            (
                RollupBucket("2024-05-01T12:00Z", "api", "INFO", 1),
                RollupBucket("2024-05-01T12:00Z", "api", "ERROR", 1),
                RollupBucket("2024-05-01T12:00Z", "worker", "WARNING", 1),
                RollupBucket("2024-05-01T12:01Z", "api", "INFO", 1),
                RollupBucket("2024-05-01T12:01Z", "api", "ERROR", 1),
                RollupBucket("2024-05-01T12:01Z", "worker", "CRITICAL", 1),
            ),
        )
        self.assertEqual(rollup.level_totals, {"DEBUG": 0, "INFO": 2, "WARNING": 1, "ERROR": 2, "CRITICAL": 1})
        self.assertEqual(list(rollup.level_totals), list(LEVELS))
        self.assertEqual(rollup.service_totals, {"api": 4, "worker": 2})
        self.assertEqual(
            rollup.top_errors,
            (
                ErrorSummary("api", "db timeout", 2, utc(0, 59).replace(microsecond=999000), utc(1)),
                ErrorSummary("worker", "oom", 1, utc(1, 10), utc(1, 10)),
            ),
        )

    def test_empty_input(self) -> None:
        rollup = rollup_events([])
        self.assertEqual(rollup.total, 0)
        self.assertEqual(rollup.buckets, ())
        self.assertEqual(rollup.level_totals, dict.fromkeys(LEVELS, 0))
        self.assertEqual(rollup.service_totals, {})
        self.assertEqual(rollup.top_errors, ())
        self.assertEqual(rollup_jsonl(""), rollup)

    def test_ordering_is_independent_of_input_order(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup_events(events), rollup_events(reversed(events)))
        self.assertEqual(rollup_events(events), rollup_events(iter(events)))

    def test_same_minute_events_share_bucket(self) -> None:
        events = [LogEvent(utc(5, second), "DEBUG", "api", "tick") for second in (0, 30, 59)]
        self.assertEqual(rollup_events(events).buckets, (RollupBucket("2024-05-01T12:05Z", "api", "DEBUG", 3),))

    def test_top_errors_tie_break_and_limit(self) -> None:
        events = [
            LogEvent(utc(0), "ERROR", "b", "x"),
            LogEvent(utc(0), "ERROR", "a", "y"),
            LogEvent(utc(0), "CRITICAL", "a", "x"),
            LogEvent(utc(1), "ERROR", "c", "z"),
            LogEvent(utc(2), "ERROR", "c", "z"),
            LogEvent(utc(0), "WARNING", "a", "ignored"),
        ]
        ranked = [(e.service, e.message, e.count) for e in rollup_events(events).top_errors]
        self.assertEqual(ranked, [("c", "z", 2), ("a", "x", 1), ("a", "y", 1), ("b", "x", 1)])
        self.assertEqual(len(rollup_events(events, top_n=2).top_errors), 2)
        self.assertEqual(rollup_events(events, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_events(events, top_n=100).top_errors), 4)

    def test_default_top_n(self) -> None:
        events = [LogEvent(utc(0), "ERROR", "api", f"e{i}") for i in range(DEFAULT_TOP_N + 3)]
        self.assertEqual(len(rollup_events(events).top_errors), DEFAULT_TOP_N)

    def test_rejects_invalid_options_and_events(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup_events([], top_n=top_n)
        with self.assertRaises(LogRollupError):
            rollup_events([{"level": "INFO"}])
        with self.assertRaises(LogRollupError):
            rollup_jsonl("{}")


if __name__ == "__main__":
    unittest.main()
