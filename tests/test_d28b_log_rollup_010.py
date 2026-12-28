import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_010 import (
    BucketCount,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    parse_jsonl,
    parse_line,
    rollup,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def ev(
    level: str = "INFO",
    service: str = "api",
    message: str = "ok",
    ts: datetime = T0,
) -> LogEvent:
    return LogEvent(timestamp=ts, level=level, service=service, message=message)


def line(**overrides: object) -> str:
    import json

    obj: dict = {
        "timestamp": "2024-01-01T12:00:00Z",
        "level": "INFO",
        "service": "api",
        "message": "ok",
    }
    obj.update(overrides)
    return json.dumps(obj)


class TestLogEvent(unittest.TestCase):
    def test_timestamp_normalised_to_utc(self) -> None:
        tz = timezone(timedelta(hours=2))
        e = ev(ts=datetime(2024, 1, 1, 14, 0, tzinfo=tz))
        self.assertEqual(e.timestamp, T0)
        self.assertEqual(e.timestamp.utcoffset(), timedelta(0))

    def test_minute_bucket_truncates_seconds_and_micros(self) -> None:
        e = ev(ts=datetime(2024, 1, 1, 12, 5, 59, 999999, tzinfo=UTC))
        self.assertEqual(e.minute_bucket, datetime(2024, 1, 1, 12, 5, tzinfo=UTC))

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "timezone-aware"):
            ev(ts=datetime(2024, 1, 1, 12, 0))

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "must be a datetime"):
            LogEvent(timestamp="2024-01-01T12:00:00Z", level="INFO", service="a", message="m")  # type: ignore[arg-type]

    def test_rejects_unknown_level(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "level must be one of"):
            ev(level="info")

    def test_rejects_non_string_level(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "level"):
            ev(level=30)  # type: ignore[arg-type]

    def test_rejects_empty_service(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "service"):
            ev(service="")

    def test_rejects_blank_service(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "service"):
            ev(service="   ")

    def test_rejects_non_string_service(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "service"):
            ev(service=None)  # type: ignore[arg-type]

    def test_rejects_non_string_message(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "message"):
            ev(message=["x"])  # type: ignore[arg-type]

    def test_empty_message_is_allowed(self) -> None:
        self.assertEqual(ev(message="").message, "")


class TestParseLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        e = parse_line(line(level="ERROR", service="db", message="boom"))
        self.assertEqual(e.level, "ERROR")
        self.assertEqual(e.service, "db")
        self.assertEqual(e.message, "boom")
        self.assertEqual(e.timestamp, T0)

    def test_offset_timestamp(self) -> None:
        e = parse_line(line(timestamp="2024-01-01T14:00:00+02:00"))
        self.assertEqual(e.timestamp, T0)

    def test_invalid_json(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 3: invalid JSON"):
            parse_line("{not json", 3)

    def test_non_string_input_is_invalid_json(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "invalid JSON"):
            parse_line(None)  # type: ignore[arg-type]

    def test_non_object_json(self) -> None:
        for raw in ("[]", "1", '"x"', "null"):
            with self.subTest(raw=raw), self.assertRaisesRegex(LogRollupError, "expected a JSON object"):
                parse_line(raw, 2)

    def test_missing_key(self) -> None:
        import json

        obj = {"timestamp": "2024-01-01T12:00:00Z", "level": "INFO", "service": "api"}
        with self.assertRaisesRegex(LogRollupError, r"missing keys \['message'\]"):
            parse_line(json.dumps(obj))

    def test_unexpected_key(self) -> None:
        with self.assertRaisesRegex(LogRollupError, r"unexpected keys \['extra'\]"):
            parse_line(line(extra=1))

    def test_timestamp_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "timestamp must be a string"):
            parse_line(line(timestamp=1700000000))

    def test_invalid_timestamp(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "invalid timestamp"):
            parse_line(line(timestamp="yesterday"))

    def test_naive_timestamp_in_line_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 4: timestamp must be timezone-aware"):
            parse_line(line(timestamp="2024-01-01T12:00:00"), 4)

    def test_bad_level_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 7: level must be one of"):
            parse_line(line(level="TRACE"), 7)

    def test_bad_service_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 1: service must be"):
            parse_line(line(service=""), 1)

    def test_bad_message_type(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "message must be a string"):
            parse_line(line(message=5))


class TestParseJsonl(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_jsonl([]), ())

    def test_blank_lines_skipped(self) -> None:
        events = parse_jsonl(["", "   \t", line(), "\n"])
        self.assertEqual(len(events), 1)

    def test_preserves_order(self) -> None:
        events = parse_jsonl([line(message="a"), line(message="b"), line(message="c")])
        self.assertEqual([e.message for e in events], ["a", "b", "c"])

    def test_error_line_number_counts_blank_lines(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 3: invalid JSON"):
            parse_jsonl([line(), "", "{bad"])

    def test_single_string_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "not a single string"):
            parse_jsonl(line())  # type: ignore[arg-type]

    def test_non_string_item_rejected(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 2: must be a string"):
            parse_jsonl([line(), 42])  # type: ignore[list-item]

    def test_accepts_generator(self) -> None:
        events = parse_jsonl(line(message=str(i)) for i in range(3))
        self.assertEqual(len(events), 3)


class TestRollupEmptyAndBasic(unittest.TestCase):
    def test_empty_input(self) -> None:
        r = rollup([])
        self.assertEqual(r, LogRollup(total=0, by_level=(), by_service=(), buckets=(), top_errors=()))

    def test_total_and_levels_in_severity_order(self) -> None:
        r = rollup([ev("ERROR"), ev("DEBUG"), ev("INFO"), ev("ERROR"), ev("CRITICAL")])
        self.assertEqual(r.total, 5)
        self.assertEqual(r.by_level, (("DEBUG", 1), ("INFO", 1), ("ERROR", 2), ("CRITICAL", 1)))

    def test_levels_with_zero_count_omitted(self) -> None:
        r = rollup([ev("WARNING")])
        self.assertEqual(r.by_level, (("WARNING", 1),))

    def test_by_service_sorted_by_name(self) -> None:
        r = rollup([ev(service="web"), ev(service="api"), ev(service="api")])
        self.assertEqual(r.by_service, (("api", 2), ("web", 1)))

    def test_buckets_group_by_minute_service_level(self) -> None:
        t_same_min = T0 + timedelta(seconds=30)
        t_next_min = T0 + timedelta(minutes=1)
        r = rollup(
            [
                ev("INFO", "api", ts=T0),
                ev("INFO", "api", ts=t_same_min),
                ev("ERROR", "api", ts=t_same_min),
                ev("INFO", "web", ts=T0),
                ev("INFO", "api", ts=t_next_min),
            ]
        )
        self.assertEqual(
            r.buckets,
            (
                BucketCount(T0, "api", "ERROR", 1),
                BucketCount(T0, "api", "INFO", 2),
                BucketCount(T0, "web", "INFO", 1),
                BucketCount(t_next_min, "api", "INFO", 1),
            ),
        )

    def test_bucket_boundary_second_59_and_next_minute(self) -> None:
        a = datetime(2024, 1, 1, 12, 0, 59, 999999, tzinfo=UTC)
        b = datetime(2024, 1, 1, 12, 1, 0, 0, tzinfo=UTC)
        r = rollup([ev(ts=a), ev(ts=b)])
        self.assertEqual(len(r.buckets), 2)
        self.assertEqual(r.buckets[0].minute, datetime(2024, 1, 1, 12, 0, tzinfo=UTC))
        self.assertEqual(r.buckets[1].minute, datetime(2024, 1, 1, 12, 1, tzinfo=UTC))

    def test_buckets_use_utc_across_offsets(self) -> None:
        tz = timezone(timedelta(hours=-5))
        r = rollup([ev(ts=datetime(2024, 1, 1, 7, 0, 10, tzinfo=tz))])
        self.assertEqual(r.buckets[0].minute, datetime(2024, 1, 1, 12, 0, tzinfo=UTC))

    def test_buckets_sorted_by_time_then_service_then_level(self) -> None:
        later = T0 + timedelta(minutes=5)
        r = rollup([ev("INFO", "b", ts=later), ev("WARNING", "a", ts=T0), ev("DEBUG", "a", ts=T0)])
        self.assertEqual(
            [(b.minute, b.service, b.level) for b in r.buckets],
            [(T0, "a", "DEBUG"), (T0, "a", "WARNING"), (later, "b", "INFO")],
        )


class TestTopErrors(unittest.TestCase):
    def test_no_errors_gives_no_top_entries(self) -> None:
        self.assertEqual(rollup([ev("INFO"), ev("WARNING")]).top_errors, ())

    def test_only_error_and_critical_counted(self) -> None:
        r = rollup([ev("WARNING", message="w"), ev("ERROR", message="e"), ev("CRITICAL", message="c")])
        self.assertEqual(
            {(t.message, t.count) for t in r.top_errors},
            {("e", 1), ("c", 1)},
        )

    def test_ordered_by_count_desc_then_service_then_message(self) -> None:
        events = [
            ev("ERROR", "web", "timeout"),
            ev("ERROR", "api", "zeta"),
            ev("ERROR", "api", "alpha"),
            ev("CRITICAL", "api", "alpha"),
            ev("ERROR", "web", "timeout"),
            ev("ERROR", "api", "beta"),
        ]
        r = rollup(events)
        self.assertEqual(
            r.top_errors,
            (
                ErrorSummary("api", "alpha", 2),
                ErrorSummary("web", "timeout", 2),
                ErrorSummary("api", "beta", 1),
                ErrorSummary("api", "zeta", 1),
            ),
        )

    def test_same_message_different_services_are_separate(self) -> None:
        r = rollup([ev("ERROR", "a", "x"), ev("ERROR", "b", "x")])
        self.assertEqual(r.top_errors, (ErrorSummary("a", "x", 1), ErrorSummary("b", "x", 1)))

    def test_top_n_limits_entries(self) -> None:
        events = [ev("ERROR", message=f"m{i}") for i in range(5)] + [ev("ERROR", message="hot")] * 3
        r = rollup(events, top_n=2)
        self.assertEqual(r.top_errors, (ErrorSummary("api", "hot", 3), ErrorSummary("api", "m0", 1)))

    def test_top_n_zero_returns_no_errors_but_keeps_totals(self) -> None:
        r = rollup([ev("ERROR")], top_n=0)
        self.assertEqual(r.top_errors, ())
        self.assertEqual(r.total, 1)

    def test_top_n_larger_than_distinct_errors(self) -> None:
        r = rollup([ev("ERROR", message="only")], top_n=100)
        self.assertEqual(len(r.top_errors), 1)

    def test_default_top_n_is_five(self) -> None:
        events = [ev("ERROR", message=f"m{i:02d}") for i in range(8)]
        self.assertEqual(len(rollup(events).top_errors), 5)

    def test_top_n_rejects_negative(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "top_n must be >= 0"):
            rollup([], top_n=-1)

    def test_top_n_rejects_bool(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "top_n must be an int"):
            rollup([], top_n=True)

    def test_top_n_rejects_float(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "top_n must be an int"):
            rollup([], top_n=2.0)  # type: ignore[arg-type]


class TestRollupValidationAndDeterminism(unittest.TestCase):
    def test_rejects_non_event_items(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "LogEvent instances"):
            rollup([ev(), {"level": "INFO"}])  # type: ignore[list-item]

    def test_accepts_generator_of_events(self) -> None:
        r = rollup(ev(message=str(i)) for i in range(4))
        self.assertEqual(r.total, 4)

    def test_output_independent_of_input_order(self) -> None:
        events = [
            ev("ERROR", "api", "x", ts=T0),
            ev("INFO", "web", "y", ts=T0 + timedelta(minutes=2)),
            ev("ERROR", "web", "z", ts=T0 + timedelta(minutes=1)),
            ev("CRITICAL", "api", "x", ts=T0),
        ]
        self.assertEqual(rollup(events), rollup(list(reversed(events))))

    def test_repeated_calls_identical(self) -> None:
        events = parse_jsonl([line(level="ERROR", message="a"), line(level="INFO")])
        self.assertEqual(rollup(events), rollup(events))

    def test_result_is_frozen(self) -> None:
        r = rollup([ev()])
        with self.assertRaises(AttributeError):
            r.total = 99  # type: ignore[misc]

    def test_end_to_end_from_jsonl(self) -> None:
        text = [
            line(timestamp="2024-01-01T12:00:05Z", level="ERROR", service="db", message="conn refused"),
            "",
            line(timestamp="2024-01-01T12:00:59Z", level="ERROR", service="db", message="conn refused"),
            line(timestamp="2024-01-01T12:01:00Z", level="INFO", service="db", message="ok"),
        ]
        r = rollup(parse_jsonl(text), top_n=1)
        self.assertEqual(r.total, 3)
        self.assertEqual(r.by_level, (("INFO", 1), ("ERROR", 2)))
        self.assertEqual(r.top_errors, (ErrorSummary("db", "conn refused", 2),))
        self.assertEqual(
            r.buckets,
            (
                BucketCount(datetime(2024, 1, 1, 12, 0, tzinfo=UTC), "db", "ERROR", 2),
                BucketCount(datetime(2024, 1, 1, 12, 1, tzinfo=UTC), "db", "INFO", 1),
            ),
        )


if __name__ == "__main__":
    unittest.main()
