import json
import unittest
from datetime import datetime, timezone

from repo_ready.d28b_log_rollup_020 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    minute_bucket,
    parse_event,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def line(timestamp: str, level: str, service: str, message: str) -> str:
    return json.dumps({"timestamp": timestamp, "level": level, "service": service, "message": message})


SAMPLE = "\n".join(
    [
        line("2024-05-01T12:00:05Z", "INFO", "api", "started"),
        line("2024-05-01T12:00:30Z", "error", "api", "db timeout"),
        line("2024-05-01T12:00:59.999Z", "ERROR", "api", "db timeout"),
        "",
        line("2024-05-01T12:01:00Z", "WARNING", "worker", "slow job"),
        line("2024-05-01T14:01:10+02:00", "CRITICAL", "worker", "out of memory"),
        line("2024-05-01T12:02:00Z", "ERROR", "api", "db timeout"),
        line("2024-05-01T12:02:01Z", "DEBUG", "api", "tick"),
    ]
)


class TestParseEvent(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        event = parse_event(
            {"timestamp": "2024-05-01T14:30:00+02:00", "level": " warning ", "service": " api ", "message": "m"}
        )
        self.assertEqual(event, LogEvent(utc(2024, 5, 1, 12, 30), "WARNING", "api", "m"))
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)

    def test_allows_empty_message_and_extra_keys(self) -> None:
        event = parse_event(
            {"timestamp": "2024-05-01T00:00:00Z", "level": "info", "service": "a", "message": "", "trace": 1}
        )
        self.assertEqual(event.message, "")

    def test_rejects_invalid_records(self) -> None:
        valid = {"timestamp": "2024-05-01T00:00:00Z", "level": "INFO", "service": "api", "message": "m"}
        cases = [
            ["not", "a", "mapping"],
            {key: value for key, value in valid.items() if key != "level"},
            {**valid, "timestamp": "2024-05-01T00:00:00"},
            {**valid, "timestamp": "yesterday"},
            {**valid, "timestamp": ""},
            {**valid, "timestamp": 1714521600},
            {**valid, "level": "WARN"},
            {**valid, "level": 3},
            {**valid, "service": "  "},
            {**valid, "service": None},
            {**valid, "message": 42},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRollupError):
                parse_event(record)

    def test_missing_keys_are_named(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "missing keys: service, message"):
            parse_event({"timestamp": "2024-05-01T00:00:00Z", "level": "INFO"})


class TestParseJsonl(unittest.TestCase):
    def test_skips_blank_lines(self) -> None:
        text = "\n  \n" + line("2024-05-01T00:00:00Z", "INFO", "api", "m") + "\r\n\n"
        self.assertEqual(parse_jsonl(text), [LogEvent(utc(2024, 5, 1), "INFO", "api", "m")])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_jsonl(""), [])
        self.assertEqual(parse_jsonl("\n\n"), [])

    def test_errors_report_line_numbers(self) -> None:
        good = line("2024-05-01T00:00:00Z", "INFO", "api", "m")
        with self.assertRaisesRegex(LogRollupError, r"^line 3: invalid JSON"):
            parse_jsonl(f"{good}\n\n{{not json\n")
        with self.assertRaisesRegex(LogRollupError, r"^line 2: log record must be a JSON object"):
            parse_jsonl(f"{good}\n[1, 2]\n")
        with self.assertRaisesRegex(LogRollupError, r"^line 1: unknown level"):
            parse_jsonl(line("2024-05-01T00:00:00Z", "LOUD", "api", "m"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_jsonl(b"{}")


class TestMinuteBucket(unittest.TestCase):
    def test_truncates_to_utc_minute(self) -> None:
        self.assertEqual(minute_bucket(utc(2024, 5, 1, 12, 0, 59, 999999)), "2024-05-01T12:00Z")
        self.assertEqual(minute_bucket(datetime.fromisoformat("2024-05-01T00:30:00+01:00")), "2024-04-30T23:30Z")

    def test_rejects_naive_or_non_datetime(self) -> None:
        for value in (datetime(2024, 5, 1), "2024-05-01T00:00Z", None):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                minute_bucket(value)


class TestRollup(unittest.TestCase):
    def test_happy_path(self) -> None:
        rollup = rollup_jsonl(SAMPLE)
        self.assertEqual(rollup.total, 7)
        self.assertEqual(
            rollup.by_level,
            (("DEBUG", 1), ("INFO", 1), ("WARNING", 1), ("ERROR", 3), ("CRITICAL", 1)),
        )
        self.assertEqual(rollup.by_service, (("api", 5), ("worker", 2)))
        self.assertEqual(
            rollup.buckets,
            (
                BucketCount("2024-05-01T12:00Z", "INFO", "api", 1),
                BucketCount("2024-05-01T12:00Z", "ERROR", "api", 2),
                BucketCount("2024-05-01T12:01Z", "WARNING", "worker", 1),
                BucketCount("2024-05-01T12:01Z", "CRITICAL", "worker", 1),
                BucketCount("2024-05-01T12:02Z", "DEBUG", "api", 1),
                BucketCount("2024-05-01T12:02Z", "ERROR", "api", 1),
            ),
        )
        self.assertEqual(
            rollup.top_errors,
            (
                ErrorSummary("api", "db timeout", 3, utc(2024, 5, 1, 12, 0, 30), utc(2024, 5, 1, 12, 2)),
                ErrorSummary(
                    "worker", "out of memory", 1, utc(2024, 5, 1, 12, 1, 10), utc(2024, 5, 1, 12, 1, 10)
                ),
            ),
        )

    def test_empty_input(self) -> None:
        empty = LogRollup(total=0, by_level=(), by_service=(), buckets=(), top_errors=())
        self.assertEqual(rollup_jsonl(""), empty)
        self.assertEqual(rollup_events([]), empty)

    def test_order_is_independent_of_input_order(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup_events(events), rollup_events(reversed(events)))
        self.assertEqual(rollup_events(events), rollup_events(iter(events)))

    def test_top_errors_tie_break_and_limit(self) -> None:
        text = "\n".join(
            [
                line("2024-05-01T00:00:00Z", "ERROR", "b", "x"),
                line("2024-05-01T00:00:01Z", "ERROR", "a", "y"),
                line("2024-05-01T00:00:02Z", "CRITICAL", "a", "x"),
                line("2024-05-01T00:00:03Z", "ERROR", "c", "z"),
                line("2024-05-01T00:00:04Z", "ERROR", "c", "z"),
            ]
        )
        ranked = [(e.service, e.message, e.count) for e in rollup_jsonl(text, top_n=10).top_errors]
        self.assertEqual(ranked, [("c", "z", 2), ("a", "x", 1), ("a", "y", 1), ("b", "x", 1)])
        self.assertEqual(len(rollup_jsonl(text, top_n=2).top_errors), 2)
        self.assertEqual(rollup_jsonl(text, top_n=1).top_errors[0].message, "z")
        self.assertEqual(rollup_jsonl(text, top_n=0).top_errors, ())

    def test_non_error_levels_are_not_summarized(self) -> None:
        text = line("2024-05-01T00:00:00Z", "WARNING", "api", "careful")
        self.assertEqual(rollup_jsonl(text).top_errors, ())

    def test_rejects_invalid_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup_events([], top_n=top_n)

    def test_rejects_non_event_items(self) -> None:
        record = {"timestamp": "2024-05-01T00:00:00Z", "level": "INFO", "service": "a", "message": "m"}
        with self.assertRaises(LogRollupError):
            rollup_events([record])

    def test_malformed_jsonl_propagates(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 1"):
            rollup_jsonl('{"timestamp": "2024-05-01T00:00:00Z"}')


if __name__ == "__main__":
    unittest.main()
