"""Unit tests for repo_ready.d28b_log_rollup_140."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_140 import (
    DEFAULT_TOP_N,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    MinuteBucket,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)

UTC = timezone.utc


def record(ts: str = "2024-05-01T08:00:00Z", level: str = "INFO", service: str = "api", message: str = "ok") -> dict:
    return {"ts": ts, "level": level, "service": service, "message": message}


def jsonl(*records: dict) -> str:
    return "\n".join(json.dumps(r) for r in records) + "\n"


def event(ts: str = "2024-05-01T08:00:00+00:00", level: str = "INFO", service: str = "api", message: str = "ok") -> LogEvent:
    return LogEvent(datetime.fromisoformat(ts), level, service, message)


class TestParseJsonl(unittest.TestCase):
    def test_parses_records_in_input_order(self) -> None:
        events = parse_jsonl(jsonl(record(message="a"), record(message="b")))
        self.assertEqual([e.message for e in events], ["a", "b"])
        self.assertEqual(events[0].timestamp, datetime(2024, 5, 1, 8, 0, tzinfo=UTC))

    def test_normalises_offsets_to_utc(self) -> None:
        (e,) = parse_jsonl(jsonl(record(ts="2024-05-01T10:00:30+02:00")))
        self.assertEqual(e.timestamp, datetime(2024, 5, 1, 8, 0, 30, tzinfo=UTC))
        self.assertEqual(e.timestamp.utcoffset(), timedelta(0))

    def test_level_is_case_insensitive(self) -> None:
        (e,) = parse_jsonl(jsonl(record(level="warning")))
        self.assertEqual(e.level, "WARNING")

    def test_blank_and_whitespace_lines_are_skipped(self) -> None:
        text = "\n   \n" + jsonl(record()) + "\t\n"
        self.assertEqual(len(parse_jsonl(text)), 1)

    def test_empty_document_yields_no_events(self) -> None:
        self.assertEqual(parse_jsonl(""), ())
        self.assertEqual(parse_jsonl("\n \n"), ())

    def test_extra_keys_are_ignored(self) -> None:
        (e,) = parse_jsonl(jsonl({**record(), "trace_id": "t-1", "extra": [1, 2]}))
        self.assertEqual(e.service, "api")

    def test_empty_message_is_allowed(self) -> None:
        (e,) = parse_jsonl(jsonl(record(message="")))
        self.assertEqual(e.message, "")

    def test_invalid_json_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 2: invalid JSON"):
            parse_jsonl(jsonl(record()) + "{not json\n")

    def test_non_finite_constant_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 1"):
            parse_jsonl('{"ts": NaN, "level": "INFO", "service": "a", "message": "m"}\n')

    def test_deeply_nested_json_is_rejected_not_crashing(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "invalid JSON"):
            parse_jsonl("[" * 200000 + "]" * 200000)

    def test_record_must_be_object(self) -> None:
        for bad in ("[]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRollupError, "must be a JSON object"):
                parse_jsonl(bad + "\n")

    def test_missing_keys_are_named(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "missing keys: level, message"):
            parse_jsonl(json.dumps({"ts": "2024-05-01T08:00:00Z", "service": "api"}) + "\n")

    def test_ts_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "ts must be a string"):
            parse_jsonl(jsonl(record(ts=1714550400)))

    def test_ts_must_be_iso_8601(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "not an ISO 8601"):
            parse_jsonl(jsonl(record(ts="yesterday")))

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "timezone-aware"):
            parse_jsonl(jsonl(record(ts="2024-05-01T08:00:00")))

    def test_timestamp_out_of_range_after_utc_conversion_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "out of range"):
            parse_jsonl(jsonl(record(ts="0001-01-01T00:00:00+01:00")))

    def test_level_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "level must be a string"):
            parse_jsonl(jsonl(record(level=["ERROR"])))

    def test_unknown_level_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "unknown level"):
            parse_jsonl(jsonl(record(level="TRACE")))

    def test_service_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "service must be a str"):
            parse_jsonl(jsonl(record(service=None)))

    def test_blank_service_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "service must not be blank"):
            parse_jsonl(jsonl(record(service="  ")))

    def test_message_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "message must be a string"):
            parse_jsonl(jsonl(record(message={"a": 1})))

    def test_invalid_record_is_rejected_even_after_valid_ones(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 3"):
            parse_jsonl(jsonl(record(), record(), record(level="NOPE")))

    def test_text_must_be_str(self) -> None:
        for bad in (b"{}", None, 5, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_jsonl(bad)  # type: ignore[arg-type]


class TestLogEvent(unittest.TestCase):
    def test_timestamp_is_normalised_to_utc(self) -> None:
        e = LogEvent(datetime(2024, 5, 1, 10, 0, tzinfo=timezone(timedelta(hours=2))), "INFO", "api", "m")
        self.assertEqual(e.timestamp, datetime(2024, 5, 1, 8, 0, tzinfo=UTC))

    def test_timestamp_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent("2024-05-01T08:00:00Z", "INFO", "api", "m")  # type: ignore[arg-type]

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "timezone-aware"):
            LogEvent(datetime(2024, 5, 1), "INFO", "api", "m")

    def test_level_must_be_canonical_string(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent(datetime(2024, 5, 1, tzinfo=UTC), 30, "api", "m")  # type: ignore[arg-type]
        with self.assertRaisesRegex(LogRollupError, "unknown level"):
            LogEvent(datetime(2024, 5, 1, tzinfo=UTC), "error", "api", "m")

    def test_service_and_message_types_are_checked(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent(datetime(2024, 5, 1, tzinfo=UTC), "INFO", b"api", "m")  # type: ignore[arg-type]
        with self.assertRaisesRegex(LogRollupError, "must not be blank"):
            LogEvent(datetime(2024, 5, 1, tzinfo=UTC), "INFO", "", "m")
        with self.assertRaises(TypeError):
            LogEvent(datetime(2024, 5, 1, tzinfo=UTC), "INFO", "api", None)  # type: ignore[arg-type]


class TestRollupBuckets(unittest.TestCase):
    def test_empty_input_gives_empty_rollup(self) -> None:
        self.assertEqual(rollup_events([]), LogRollup(0, (), ()))
        self.assertEqual(rollup_jsonl(""), LogRollup(0, (), ()))

    def test_minute_boundary_splits_buckets(self) -> None:
        result = rollup_events([
            event("2024-05-01T08:00:59+00:00"),
            event("2024-05-01T08:01:00+00:00"),
        ])
        self.assertEqual(
            [(b.minute, b.count) for b in result.buckets],
            [("2024-05-01T08:00Z", 1), ("2024-05-01T08:01Z", 1)],
        )

    def test_offsets_share_a_bucket_after_utc_conversion(self) -> None:
        result = rollup_jsonl(jsonl(record(ts="2024-05-01T10:00:10+02:00"), record(ts="2024-05-01T08:00:50Z")))
        self.assertEqual(result.buckets, (MinuteBucket("2024-05-01T08:00Z", "api", "INFO", 2),))

    def test_counts_by_minute_service_and_level(self) -> None:
        result = rollup_events([
            event(level="INFO", service="api"),
            event(level="INFO", service="api"),
            event(level="WARNING", service="api"),
            event(level="INFO", service="web"),
        ])
        self.assertEqual(result.total_events, 4)
        self.assertEqual(
            result.buckets,
            (
                MinuteBucket("2024-05-01T08:00Z", "api", "INFO", 2),
                MinuteBucket("2024-05-01T08:00Z", "api", "WARNING", 1),
                MinuteBucket("2024-05-01T08:00Z", "web", "INFO", 1),
            ),
        )

    def test_buckets_sorted_by_minute_then_service_then_severity(self) -> None:
        result = rollup_events([
            event("2024-05-01T08:01:00+00:00", "DEBUG", "a"),
            event("2024-05-01T08:00:00+00:00", "CRITICAL", "b"),
            event("2024-05-01T08:00:00+00:00", "DEBUG", "b"),
            event("2024-05-01T08:00:00+00:00", "INFO", "a"),
            event("2024-05-01T08:00:00+00:00", "DEBUG", "a"),
        ])
        self.assertEqual(
            [(b.minute, b.service, b.level) for b in result.buckets],
            [
                ("2024-05-01T08:00Z", "a", "DEBUG"),
                ("2024-05-01T08:00Z", "a", "INFO"),
                ("2024-05-01T08:00Z", "b", "DEBUG"),
                ("2024-05-01T08:00Z", "b", "CRITICAL"),
                ("2024-05-01T08:01Z", "a", "DEBUG"),
            ],
        )

    def test_minute_key_is_zero_padded_for_early_years(self) -> None:
        result = rollup_events([event("0500-01-01T00:00:00+00:00")])
        self.assertEqual(result.buckets[0].minute, "0500-01-01T00:00Z")

    def test_result_is_independent_of_input_order(self) -> None:
        events = [
            event("2024-05-01T08:00:00+00:00", "ERROR", "api", "x"),
            event("2024-05-01T08:00:01+00:00", "ERROR", "web", "y"),
            event("2024-05-01T08:02:00+00:00", "INFO", "api", "ok"),
            event("2024-05-01T08:00:30+00:00", "ERROR", "api", "x"),
        ]
        self.assertEqual(rollup_events(events), rollup_events(list(reversed(events))))

    def test_rollup_accepts_any_iterable(self) -> None:
        result = rollup_events(iter([event()]))
        self.assertEqual(result.total_events, 1)


class TestTopErrors(unittest.TestCase):
    def test_only_error_and_critical_count_as_errors(self) -> None:
        result = rollup_events([event(level="WARNING", message="w"), event(level="INFO", message="i")])
        self.assertEqual(result.top_errors, ())

    def test_error_and_critical_are_grouped_together(self) -> None:
        result = rollup_events([
            event(level="ERROR", message="db down"),
            event(level="CRITICAL", message="db down"),
        ])
        self.assertEqual([(s.count) for s in result.top_errors], [2])

    def test_grouping_is_per_service_and_message(self) -> None:
        result = rollup_events([
            event(level="ERROR", service="api", message="boom"),
            event(level="ERROR", service="web", message="boom"),
            event(level="ERROR", service="api", message="other"),
        ])
        self.assertEqual(len(result.top_errors), 3)
        self.assertTrue(all(s.count == 1 for s in result.top_errors))

    def test_sorted_by_count_then_service_then_message(self) -> None:
        events = (
            [event(level="ERROR", service="web", message="a")] * 2
            + [event(level="ERROR", service="api", message="z")] * 2
            + [event(level="ERROR", service="api", message="b")]
            + [event(level="ERROR", service="api", message="a")] * 3
        )
        result = rollup_events(events)
        self.assertEqual(
            [(s.service, s.message, s.count) for s in result.top_errors],
            [("api", "a", 3), ("api", "z", 2), ("web", "a", 2), ("api", "b", 1)],
        )

    def test_top_n_truncates(self) -> None:
        events = [event(level="ERROR", message=f"m{i}") for i in range(5)]
        self.assertEqual(len(rollup_events(events, top_n=2).top_errors), 2)

    def test_top_n_zero_gives_no_summaries_but_keeps_buckets(self) -> None:
        result = rollup_events([event(level="ERROR")], top_n=0)
        self.assertEqual(result.top_errors, ())
        self.assertEqual(len(result.buckets), 1)

    def test_default_top_n_is_five(self) -> None:
        self.assertEqual(DEFAULT_TOP_N, 5)
        events = [event(level="ERROR", message=f"m{i}") for i in range(7)]
        self.assertEqual(len(rollup_events(events).top_errors), 5)

    def test_first_and_last_seen_span_the_group(self) -> None:
        result = rollup_events([
            event("2024-05-01T09:00:00+00:00", "ERROR", "api", "x"),
            event("2024-05-01T07:30:00+00:00", "ERROR", "api", "x"),
            event("2024-05-01T08:15:00+00:00", "CRITICAL", "api", "x"),
        ])
        (summary,) = result.top_errors
        self.assertEqual(summary.first_seen, datetime(2024, 5, 1, 7, 30, tzinfo=UTC))
        self.assertEqual(summary.last_seen, datetime(2024, 5, 1, 9, 0, tzinfo=UTC))
        self.assertEqual(summary.count, 3)

    def test_error_summary_is_typed(self) -> None:
        (summary,) = rollup_events([event(level="ERROR")]).top_errors
        self.assertIsInstance(summary, ErrorSummary)

    def test_message_is_part_of_grouping_key_exactly(self) -> None:
        result = rollup_events([event(level="ERROR", message="x"), event(level="ERROR", message="x ")])
        self.assertEqual(len(result.top_errors), 2)


class TestRollupValidation(unittest.TestCase):
    def test_events_must_be_iterable(self) -> None:
        for bad in (None, 5, 1.5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                rollup_events(bad)  # type: ignore[arg-type]

    def test_events_must_contain_log_events(self) -> None:
        for bad in (record(), "INFO", None, ("api",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                rollup_events([event(), bad])  # type: ignore[list-item]

    def test_top_n_must_be_int(self) -> None:
        for bad in (True, False, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                rollup_events([], top_n=bad)  # type: ignore[arg-type]

    def test_top_n_must_not_be_negative(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "negative"):
            rollup_events([], top_n=-1)

    def test_rollup_jsonl_validates_top_n_and_text(self) -> None:
        with self.assertRaises(TypeError):
            rollup_jsonl(jsonl(record()), top_n=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(LogRollupError, "negative"):
            rollup_jsonl(jsonl(record()), top_n=-2)
        with self.assertRaises(TypeError):
            rollup_jsonl(b"", top_n=1)  # type: ignore[arg-type]

    def test_rollup_jsonl_end_to_end(self) -> None:
        text = jsonl(
            record(ts="2024-05-01T08:00:10Z", level="error", message="timeout"),
            record(ts="2024-05-01T08:00:20Z", level="ERROR", message="timeout"),
            record(ts="2024-05-01T08:01:00Z", level="info", service="web"),
        )
        result = rollup_jsonl(text, top_n=1)
        self.assertEqual(result.total_events, 3)
        self.assertEqual(
            result.buckets,
            (
                MinuteBucket("2024-05-01T08:00Z", "api", "ERROR", 2),
                MinuteBucket("2024-05-01T08:01Z", "web", "INFO", 1),
            ),
        )
        self.assertEqual([(s.message, s.count) for s in result.top_errors], [("timeout", 2)])


if __name__ == "__main__":
    unittest.main()
