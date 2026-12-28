import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_080 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_event,
    parse_jsonl,
    rollup,
    rollup_jsonl,
)


def line(timestamp: str, level: str, service: str, message: str, **extra: object) -> str:
    record = {"timestamp": timestamp, "level": level, "service": service, "message": message, **extra}
    return json.dumps(record)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


SAMPLE = "\n".join(
    [
        line("2024-05-01T12:00:05Z", "INFO", "api", "request ok"),
        line("2024-05-01T12:00:30Z", "error", "api", "db timeout"),
        line("2024-05-01T12:00:59.999Z", "ERROR", "api", "db timeout"),
        line("2024-05-01T12:01:00Z", "WARNING", "worker", "slow job"),
        line("2024-05-01T14:01:10+02:00", "CRITICAL", "worker", "out of memory"),
        "",
        line("2024-05-01T12:02:00Z", "DEBUG", "api", "trace", request_id="r1"),
        line("2024-05-01T12:03:00Z", "ERROR", "api", "db timeout"),
    ]
)


class TestParseEvent(unittest.TestCase):
    def test_normalises_level_service_and_timezone(self) -> None:
        event = parse_event(
            {"timestamp": "2024-05-01T14:01:10+02:00", "level": " warning ", "service": " api ", "message": "m"}
        )
        self.assertEqual(event, LogEvent(utc("2024-05-01T12:01:10"), "WARNING", "api", "m"))
        self.assertEqual(event.timestamp.tzinfo, timezone.utc)
        self.assertEqual(event.minute, "2024-05-01T12:01Z")

    def test_empty_message_is_allowed(self) -> None:
        event = parse_event({"timestamp": "2024-05-01T00:00:00Z", "level": "INFO", "service": "a", "message": ""})
        self.assertEqual(event.message, "")

    def test_rejects_invalid_records(self) -> None:
        base = {"timestamp": "2024-05-01T00:00:00Z", "level": "INFO", "service": "api", "message": "m"}
        cases = [
            {k: v for k, v in base.items() if k != "timestamp"},
            {k: v for k, v in base.items() if k != "message"},
            {**base, "timestamp": "yesterday"},
            {**base, "timestamp": "2024-05-01T00:00:00"},
            {**base, "timestamp": 1714521600},
            {**base, "level": "WARN"},
            {**base, "level": "FATAL"},
            {**base, "level": 40},
            {**base, "service": ""},
            {**base, "service": "   "},
            {**base, "service": None},
            {**base, "message": ["m"]},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRollupError):
                parse_event(record)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(["timestamp"])  # type: ignore[arg-type]


class TestLogEvent(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        aware = utc("2024-05-01T00:00:00")
        cases = [
            (datetime(2024, 5, 1), "INFO", "api", "m"),
            ("2024-05-01T00:00:00Z", "INFO", "api", "m"),
            (aware, "info", "api", "m"),
            (aware, "INFO", "", "m"),
            (aware, "INFO", "api", None),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(LogRollupError):
                LogEvent(*args)  # type: ignore[arg-type]

    def test_converts_offset_to_utc(self) -> None:
        local = datetime(2024, 5, 1, 0, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        event = LogEvent(local, "INFO", "api", "m")
        self.assertEqual(event.timestamp, utc("2024-04-30T19:00:00"))
        self.assertEqual(event.minute, "2024-04-30T19:00Z")


class TestParseJsonl(unittest.TestCase):
    def test_skips_blank_lines_and_ignores_extra_keys(self) -> None:
        events = parse_jsonl(SAMPLE + "\n\n   \n")
        self.assertEqual(len(events), 7)
        self.assertEqual(events[-2].message, "trace")

    def test_empty_input(self) -> None:
        self.assertEqual(parse_jsonl(""), ())
        self.assertEqual(parse_jsonl("\n \r\n"), ())

    def test_errors_report_line_numbers(self) -> None:
        good = line("2024-05-01T00:00:00Z", "INFO", "api", "m")
        cases = {
            "{not json": "line 2: invalid JSON",
            "[1, 2]": "line 2: event must be a JSON object",
            '"text"': "line 2: event must be a JSON object",
            line("2024-05-01T00:00:00Z", "NOPE", "api", "m"): "line 2: level must be one of",
            json.dumps({"level": "INFO"}): "line 2: missing required key 'timestamp'",
        }
        for bad, expected in cases.items():
            with self.subTest(bad=bad):
                with self.assertRaises(LogRollupError) as ctx:
                    parse_jsonl(good + "\n" + bad)
                self.assertTrue(str(ctx.exception).startswith(expected), str(ctx.exception))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_jsonl(b"{}")  # type: ignore[arg-type]


class TestRollup(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = rollup_jsonl(SAMPLE)
        self.assertIsInstance(result, LogRollup)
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
                BucketCount("2024-05-01T12:03Z", "api", "ERROR", 1),
            ),
        )
        self.assertEqual(
            result.top_errors,
            (
                ErrorSummary(
                    "api", "db timeout", 3, utc("2024-05-01T12:00:30"), utc("2024-05-01T12:03:00")
                ),
                ErrorSummary(
                    "worker", "out of memory", 1, utc("2024-05-01T12:01:10"), utc("2024-05-01T12:01:10")
                ),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(rollup([]), LogRollup(0, (), (), (), ()))
        self.assertEqual(rollup_jsonl(""), LogRollup(0, (), (), (), ()))

    def test_order_independent(self) -> None:
        events = parse_jsonl(SAMPLE)
        self.assertEqual(rollup(events), rollup(reversed(events)))
        self.assertEqual(rollup(iter(events)), rollup(sorted(events, key=lambda e: e.message)))

    def test_minute_boundaries(self) -> None:
        text = "\n".join(
            [
                line("2024-12-31T23:59:59.999999Z", "INFO", "a", "m"),
                line("2025-01-01T00:00:00Z", "INFO", "a", "m"),
            ]
        )
        minutes = [bucket.minute for bucket in rollup_jsonl(text).buckets]
        self.assertEqual(minutes, ["2024-12-31T23:59Z", "2025-01-01T00:00Z"])

    def test_top_errors_tie_break_and_limit(self) -> None:
        text = "\n".join(
            [
                line("2024-05-01T00:00:00Z", "ERROR", "b", "x"),
                line("2024-05-01T00:00:00Z", "ERROR", "a", "y"),
                line("2024-05-01T00:00:00Z", "ERROR", "a", "x"),
                line("2024-05-01T00:00:00Z", "CRITICAL", "c", "z"),
                line("2024-05-01T00:00:01Z", "CRITICAL", "c", "z"),
                line("2024-05-01T00:00:00Z", "WARNING", "a", "not an error"),
            ]
        )
        keys = [(s.service, s.message, s.count) for s in rollup_jsonl(text).top_errors]
        self.assertEqual(keys, [("c", "z", 2), ("a", "x", 1), ("a", "y", 1), ("b", "x", 1)])
        self.assertEqual(len(rollup_jsonl(text, top_n=2).top_errors), 2)
        self.assertEqual(rollup_jsonl(text, top_n=0).top_errors, ())
        self.assertEqual(len(rollup_jsonl(text, top_n=100).top_errors), 4)

    def test_same_message_different_service_is_separate(self) -> None:
        text = "\n".join(
            [
                line("2024-05-01T00:00:00Z", "ERROR", "a", "boom"),
                line("2024-05-01T00:00:00Z", "ERROR", "b", "boom"),
            ]
        )
        self.assertEqual([s.service for s in rollup_jsonl(text).top_errors], ["a", "b"])

    def test_rejects_bad_top_n(self) -> None:
        for top_n in (-1, True, 1.5, "3", None):
            with self.subTest(top_n=top_n), self.assertRaises(LogRollupError):
                rollup([], top_n=top_n)  # type: ignore[arg-type]

    def test_rejects_non_event_items(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup([{"timestamp": "2024-05-01T00:00:00Z"}])  # type: ignore[list-item]

    def test_results_are_immutable(self) -> None:
        result = rollup_jsonl(SAMPLE)
        with self.assertRaises(AttributeError):
            result.total = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
