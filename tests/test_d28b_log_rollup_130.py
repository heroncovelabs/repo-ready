import dataclasses
import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_130 import (
    ERROR_LEVELS,
    LEVELS,
    ErrorSummary,
    LogEvent,
    LogRollupError,
    MinuteBucket,
    Rollup,
    parse_events,
    parse_line,
    rollup,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def line(ts="2024-01-01T12:00:00Z", level="INFO", service="api", message="ok", **extra) -> str:
    record = {"ts": ts, "level": level, "service": service, "message": message, **extra}
    return json.dumps(record)


def event(minute=0, second=0, level="INFO", service="api", message="ok") -> LogEvent:
    return LogEvent(T0 + timedelta(minutes=minute, seconds=second), level, service, message)


class TestLogEventConstruction(unittest.TestCase):
    def test_valid_event_is_stored(self) -> None:
        e = event(level="ERROR", service="db", message="boom")
        self.assertEqual((e.level, e.service, e.message), ("ERROR", "db", "boom"))

    def test_timestamp_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        e = LogEvent(datetime(2024, 1, 1, 14, 30, tzinfo=plus_two), "INFO", "api", "x")
        self.assertEqual(e.timestamp, datetime(2024, 1, 1, 12, 30, tzinfo=UTC))
        self.assertEqual(e.timestamp.utcoffset(), timedelta(0))

    def test_naive_timestamp_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 1, 1), "INFO", "api", "x")

    def test_non_datetime_timestamp_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent("2024-01-01T00:00:00Z", "INFO", "api", "x")

    def test_timestamp_out_of_range_is_rejected(self) -> None:
        plus = timezone(timedelta(hours=-5))
        with self.assertRaises(LogRollupError):
            LogEvent(datetime.max.replace(tzinfo=plus), "INFO", "api", "x")

    def test_unknown_level_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "WARN", "api", "x")

    def test_lowercase_level_is_rejected_at_construction(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "info", "api", "x")

    def test_non_string_level_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, ["INFO"], "api", "x")

    def test_empty_service_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "INFO", "", "x")

    def test_blank_service_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "INFO", "   ", "x")

    def test_non_string_service_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "INFO", ["api"], "x")

    def test_non_string_message_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(T0, "INFO", "api", None)

    def test_event_is_frozen(self) -> None:
        e = event()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            e.level = "ERROR"  # type: ignore[misc]


class TestParseLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        e = parse_line(line(level="error", service="api", message="disk full"))
        self.assertEqual(e.level, "ERROR")
        self.assertEqual(e.service, "api")
        self.assertEqual(e.message, "disk full")
        self.assertEqual(e.timestamp, T0)

    def test_offset_timestamp_is_converted(self) -> None:
        e = parse_line(line(ts="2024-01-01T13:00:00+01:00"))
        self.assertEqual(e.timestamp, T0)

    def test_extra_fields_are_ignored(self) -> None:
        e = parse_line(line(request_id="r-1"))
        self.assertEqual(e.message, "ok")

    def test_empty_message_is_allowed(self) -> None:
        self.assertEqual(parse_line(line(message="")).message, "")

    def test_invalid_json_names_line(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 7"):
            parse_line("{not json", 7)

    def test_deeply_nested_json_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line("[" * 100000)

    def test_non_object_record_is_rejected(self) -> None:
        for text in ("[]", "42", '"text"', "null"):
            with self.subTest(text=text), self.assertRaises(LogRollupError):
                parse_line(text)

    def test_missing_field_is_named(self) -> None:
        record = json.dumps({"ts": "2024-01-01T12:00:00Z", "level": "INFO", "service": "api"})
        with self.assertRaisesRegex(LogRollupError, "message"):
            parse_line(record)

    def test_each_required_field_is_checked(self) -> None:
        for field in ("ts", "level", "service", "message"):
            record = {"ts": "2024-01-01T12:00:00Z", "level": "INFO", "service": "api", "message": "m"}
            del record[field]
            with self.subTest(field=field), self.assertRaises(LogRollupError):
                parse_line(json.dumps(record))

    def test_non_string_ts_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(ts=1704110400))

    def test_invalid_timestamp_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(ts="yesterday"))

    def test_naive_timestamp_string_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(ts="2024-01-01T12:00:00"))

    def test_non_string_level_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(level=30))

    def test_unknown_level_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(level="TRACE"))

    def test_non_string_service_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(service=None))

    def test_non_string_message_is_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_line(line(message={"a": 1}))

    def test_wrong_argument_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_line(b"{}")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_line(line(), "1")  # type: ignore[arg-type]

    def test_invalid_line_number_raises_value_error(self) -> None:
        for number in (0, -3):
            with self.subTest(number=number), self.assertRaises(ValueError):
                parse_line(line(), number)
        with self.assertRaises(TypeError):
            parse_line(line(), True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_line(line(), 1.0)  # type: ignore[arg-type]


class TestParseEvents(unittest.TestCase):
    def test_empty_input_gives_empty_list(self) -> None:
        self.assertEqual(parse_events([]), [])

    def test_blank_lines_are_skipped(self) -> None:
        events = parse_events(["", "   ", line(message="a"), "\t", line(message="b")])
        self.assertEqual([e.message for e in events], ["a", "b"])

    def test_order_of_input_is_preserved(self) -> None:
        events = parse_events([line(message="z"), line(message="a")])
        self.assertEqual([e.message for e in events], ["z", "a"])

    def test_error_reports_physical_line_number(self) -> None:
        with self.assertRaisesRegex(LogRollupError, "line 3"):
            parse_events([line(), "", "{bad"])

    def test_string_instead_of_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_events(line())  # type: ignore[arg-type]

    def test_non_string_item_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_events([line(), None])  # type: ignore[list-item]

    def test_none_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_events(None)  # type: ignore[arg-type]


class TestRollupEmptyAndBoundaries(unittest.TestCase):
    def test_empty_input(self) -> None:
        r = rollup([])
        self.assertEqual(r, Rollup((), (), (), 0))

    def test_top_n_one_limits_errors(self) -> None:
        events = [event(message="a", level="ERROR"), event(message="b", level="ERROR")]
        self.assertEqual(len(rollup(events, top_n=1).top_errors), 1)

    def test_top_n_larger_than_errors_returns_all(self) -> None:
        events = [event(message="a", level="ERROR")]
        self.assertEqual(len(rollup(events, top_n=1000).top_errors), 1)

    def test_top_n_zero_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup([], top_n=0)

    def test_negative_top_n_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup([], top_n=-1)

    def test_top_n_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup([], top_n=True)  # type: ignore[arg-type]

    def test_top_n_float_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup([], top_n=2.0)  # type: ignore[arg-type]

    def test_minute_boundary_splits_buckets(self) -> None:
        r = rollup([event(second=59), event(minute=1, second=0)])
        self.assertEqual([b.count for b in r.buckets], [1, 1])

    def test_same_minute_shares_bucket(self) -> None:
        r = rollup([event(second=0), event(second=59)])
        self.assertEqual(len(r.buckets), 1)
        self.assertEqual(r.buckets[0].count, 2)

    def test_sub_second_precision_is_ignored_for_bucketing(self) -> None:
        r = rollup([LogEvent(T0.replace(microsecond=999999), "INFO", "api", "x")])
        self.assertEqual(r.buckets[0].minute, T0)

    def test_non_iterable_events_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup(None)  # type: ignore[arg-type]

    def test_string_events_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup("abc")  # type: ignore[arg-type]

    def test_non_event_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup([event(), {"level": "INFO"}])  # type: ignore[list-item]


class TestRollupAggregation(unittest.TestCase):
    def test_buckets_grouped_by_minute_service_level(self) -> None:
        events = [
            event(minute=0, service="api", level="INFO"),
            event(minute=0, service="api", level="INFO"),
            event(minute=0, service="api", level="ERROR", message="x"),
            event(minute=0, service="db", level="INFO"),
            event(minute=1, service="api", level="INFO"),
        ]
        r = rollup(events)
        self.assertEqual(
            r.buckets,
            (
                MinuteBucket(T0, "api", "ERROR", 1),
                MinuteBucket(T0, "api", "INFO", 2),
                MinuteBucket(T0, "db", "INFO", 1),
                MinuteBucket(T0 + timedelta(minutes=1), "api", "INFO", 1),
            ),
        )

    def test_level_totals_in_severity_order(self) -> None:
        events = [
            event(level="CRITICAL", message="c"),
            event(level="DEBUG"),
            event(level="DEBUG"),
            event(level="WARNING"),
        ]
        self.assertEqual(
            rollup(events).level_totals,
            (("DEBUG", 2), ("WARNING", 1), ("CRITICAL", 1)),
        )

    def test_levels_without_events_are_omitted(self) -> None:
        self.assertEqual(rollup([event(level="INFO")]).level_totals, (("INFO", 1),))

    def test_total_events_counts_all_levels(self) -> None:
        events = [event(level=lvl, message="m") for lvl in LEVELS]
        self.assertEqual(rollup(events).total_events, len(LEVELS))

    def test_info_events_do_not_appear_in_top_errors(self) -> None:
        self.assertEqual(rollup([event(level="WARNING", message="w")]).top_errors, ())

    def test_error_and_critical_both_count_as_errors(self) -> None:
        events = [event(level="ERROR", message="m"), event(level="CRITICAL", message="m")]
        self.assertEqual(rollup(events).top_errors, (ErrorSummary("api", "m", 2),))

    def test_error_levels_constant(self) -> None:
        self.assertEqual(ERROR_LEVELS, frozenset({"ERROR", "CRITICAL"}))

    def test_top_errors_ranked_by_count_then_service_then_message(self) -> None:
        events = [
            event(level="ERROR", service="b", message="x"),
            event(level="ERROR", service="a", message="z"),
            event(level="ERROR", service="a", message="y"),
            event(level="ERROR", service="a", message="y"),
            event(level="ERROR", service="b", message="x"),
            event(level="ERROR", service="a", message="z"),
        ]
        self.assertEqual(
            rollup(events).top_errors,
            (
                ErrorSummary("a", "y", 2),
                ErrorSummary("a", "z", 2),
                ErrorSummary("b", "x", 2),
            ),
        )

    def test_top_errors_truncated_to_top_n(self) -> None:
        events = [event(level="ERROR", message=f"m{i}") for i in range(4)]
        events.append(event(level="ERROR", message="m0"))
        top = rollup(events, top_n=2).top_errors
        self.assertEqual(top, (ErrorSummary("api", "m0", 2), ErrorSummary("api", "m1", 1)))

    def test_default_top_n_is_five(self) -> None:
        events = [event(level="ERROR", message=f"m{i:02d}") for i in range(8)]
        self.assertEqual(len(rollup(events).top_errors), 5)

    def test_result_is_independent_of_input_order(self) -> None:
        events = [
            event(minute=2, level="ERROR", service="s", message="a"),
            event(minute=0, level="INFO", service="t"),
            event(minute=1, level="ERROR", service="s", message="b"),
            event(minute=0, level="ERROR", service="s", message="a"),
        ]
        self.assertEqual(rollup(events), rollup(list(reversed(events))))

    def test_generator_input_is_accepted(self) -> None:
        r = rollup(e for e in [event(level="ERROR", message="m")])
        self.assertEqual(r.total_events, 1)

    def test_timezone_offsets_bucket_in_utc(self) -> None:
        plus = timezone(timedelta(hours=3))
        a = LogEvent(datetime(2024, 1, 1, 15, 0, 30, tzinfo=plus), "INFO", "api", "x")
        b = LogEvent(T0, "INFO", "api", "x")
        r = rollup([a, b])
        self.assertEqual(len(r.buckets), 1)
        self.assertEqual(r.buckets[0].minute, T0)
        self.assertEqual(r.buckets[0].count, 2)

    def test_end_to_end_from_jsonl(self) -> None:
        lines = [
            line(ts="2024-01-01T12:00:05Z", level="error", message="timeout"),
            "",
            line(ts="2024-01-01T12:00:40Z", level="info", service="db"),
            line(ts="2024-01-01T12:01:00Z", level="ERROR", message="timeout"),
        ]
        r = rollup(parse_events(lines))
        self.assertEqual(r.total_events, 3)
        self.assertEqual(r.top_errors, (ErrorSummary("api", "timeout", 2),))
        self.assertEqual(len(r.buckets), 3)

    def test_rollup_is_deterministic(self) -> None:
        events = [event(minute=i % 3, level="ERROR", message=f"m{i % 4}") for i in range(20)]
        self.assertEqual(rollup(events, top_n=3), rollup(events, top_n=3))


class TestDataclassesAreFrozen(unittest.TestCase):
    def test_result_types_are_frozen(self) -> None:
        r = rollup([event(level="ERROR", message="m")])
        for obj in (r, r.buckets[0], r.top_errors[0]):
            with self.subTest(obj=type(obj).__name__), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(obj, dataclasses.fields(obj)[0].name, None)


if __name__ == "__main__":
    unittest.main()
