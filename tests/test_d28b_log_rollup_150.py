import json
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28b_log_rollup_150 import (
    ErrorSummary,
    LevelCount,
    LogEvent,
    LogRollupError,
    MinuteBucket,
    RollupReport,
    ServiceCount,
    parse_event,
    rollup_events,
    rollup_lines,
)

UTC = timezone.utc


def line(ts="2024-03-01T10:00:05+00:00", level="INFO", service="api", **extra) -> str:
    record = {"ts": ts, "level": level, "service": service}
    record.update(extra)
    return json.dumps(record)


def ev(ts=datetime(2024, 3, 1, 10, 0, 5, tzinfo=UTC), level="INFO", service="api", message=""):
    return LogEvent(ts, level, service, message)


class TestParseEvent(unittest.TestCase):
    def test_happy_path_fields(self) -> None:
        event = parse_event(line(message="started"))
        self.assertEqual(event.timestamp, datetime(2024, 3, 1, 10, 0, 5, tzinfo=UTC))
        self.assertEqual(event.level, "INFO")
        self.assertEqual(event.service, "api")
        self.assertEqual(event.message, "started")

    def test_message_defaults_to_empty(self) -> None:
        self.assertEqual(parse_event(line()).message, "")

    def test_extra_members_ignored(self) -> None:
        self.assertEqual(parse_event(line(host="h1", extra=[1, 2])).service, "api")

    def test_offset_timestamp_is_kept_and_bucketed_in_utc(self) -> None:
        event = parse_event(line(ts="2024-03-01T12:30:00+02:00"))
        self.assertEqual(event.minute, "2024-03-01T10:30Z")

    def test_minute_truncates_seconds_and_microseconds(self) -> None:
        event = parse_event(line(ts="2024-03-01T10:00:59.999999+00:00"))
        self.assertEqual(event.minute, "2024-03-01T10:00Z")

    def test_invalid_json_rejected(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event("{not json", 7)
        self.assertIn("line 7", str(ctx.exception))

    def test_nan_constant_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event('{"ts": NaN, "level": "INFO", "service": "api"}')

    def test_deeply_nested_json_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event("[" * 100000 + "]" * 100000)

    def test_non_object_record_rejected(self) -> None:
        for text in ("[]", '"x"', "1", "null"):
            with self.subTest(text=text), self.assertRaises(LogRollupError):
                parse_event(text)

    def test_missing_ts_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event('{"level": "INFO", "service": "api"}')

    def test_non_string_ts_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(ts=1709287205))

    def test_unparseable_ts_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(ts="yesterday"))

    def test_naive_ts_rejected(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            parse_event(line(ts="2024-03-01T10:00:00"))
        self.assertIn("timezone-aware", str(ctx.exception))

    def test_date_only_ts_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(ts="2024-03-01"))

    def test_missing_level_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event('{"ts": "2024-03-01T10:00:00+00:00", "service": "api"}')

    def test_lowercase_level_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(level="info"))

    def test_unknown_level_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(level="TRACE"))

    def test_non_string_level_rejected(self) -> None:
        for value in (["ERROR"], 40, None, True):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_event(line(level=value))

    def test_missing_service_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event('{"ts": "2024-03-01T10:00:00+00:00", "level": "INFO"}')

    def test_blank_service_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_event(line(service=value))

    def test_non_string_service_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            parse_event(line(service={"name": "api"}))

    def test_non_string_message_rejected(self) -> None:
        for value in (["x"], 3, None):
            with self.subTest(value=value), self.assertRaises(LogRollupError):
                parse_event(line(message=value))

    def test_line_number_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            parse_event(line(), 0)
        for value in (True, "1", 1.0):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_event(line(), value)

    def test_line_must_be_str(self) -> None:
        for value in (b"{}", None, 5):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_event(value)

    def test_out_of_range_timestamp_rejected(self) -> None:
        # Year 1 at UTC-05:00 is still representable, but UTC conversion of
        # the minimum datetime with a positive offset overflows.
        with self.assertRaises(LogRollupError):
            parse_event(line(ts="0001-01-01T00:00:00+01:00")).minute


class TestLogEventValidation(unittest.TestCase):
    def test_timestamp_must_be_datetime(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent("2024-03-01", "INFO", "api")

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 3, 1), "INFO", "api")

    def test_level_must_be_known(self) -> None:
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 3, 1, tzinfo=UTC), "info", "api")

    def test_service_must_be_str_and_non_blank(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent(datetime(2024, 3, 1, tzinfo=UTC), "INFO", 7)
        with self.assertRaises(LogRollupError):
            LogEvent(datetime(2024, 3, 1, tzinfo=UTC), "INFO", " ")

    def test_message_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            LogEvent(datetime(2024, 3, 1, tzinfo=UTC), "INFO", "api", None)


class TestRollupEvents(unittest.TestCase):
    def test_empty_input_gives_empty_report(self) -> None:
        self.assertEqual(rollup_events([]), RollupReport(total=0))

    def test_generator_input_accepted(self) -> None:
        report = rollup_events(ev() for _ in range(3))
        self.assertEqual(report.total, 3)

    def test_counts_by_level_in_severity_order(self) -> None:
        events = [ev(level="ERROR"), ev(level="DEBUG"), ev(level="ERROR"), ev(level="INFO")]
        report = rollup_events(events)
        self.assertEqual(
            report.by_level,
            (LevelCount("DEBUG", 1), LevelCount("INFO", 1), LevelCount("ERROR", 2)),
        )

    def test_levels_with_no_events_are_omitted(self) -> None:
        report = rollup_events([ev(level="WARNING")])
        self.assertEqual(report.by_level, (LevelCount("WARNING", 1),))

    def test_counts_by_service_sorted_by_name(self) -> None:
        events = [ev(service="web"), ev(service="api"), ev(service="web")]
        report = rollup_events(events)
        self.assertEqual(report.by_service, (ServiceCount("api", 1), ServiceCount("web", 2)))

    def test_buckets_split_by_minute_service_and_level(self) -> None:
        base = datetime(2024, 3, 1, 10, 0, tzinfo=UTC)
        events = [
            ev(ts=base + timedelta(seconds=5), service="api", level="INFO"),
            ev(ts=base + timedelta(seconds=59), service="api", level="INFO"),
            ev(ts=base + timedelta(seconds=60), service="api", level="INFO"),
            ev(ts=base, service="api", level="ERROR"),
            ev(ts=base, service="db", level="INFO"),
        ]
        report = rollup_events(events)
        self.assertEqual(
            report.buckets,
            (
                MinuteBucket("2024-03-01T10:00Z", "api", "INFO", 2),
                MinuteBucket("2024-03-01T10:00Z", "api", "ERROR", 1),
                MinuteBucket("2024-03-01T10:00Z", "db", "INFO", 1),
                MinuteBucket("2024-03-01T10:01Z", "api", "INFO", 1),
            ),
        )

    def test_bucket_order_is_independent_of_input_order(self) -> None:
        events = [
            ev(ts=datetime(2024, 3, 1, 10, 1, tzinfo=UTC), service="b"),
            ev(ts=datetime(2024, 3, 1, 10, 0, tzinfo=UTC), service="a"),
        ]
        forward = rollup_events(events)
        backward = rollup_events(list(reversed(events)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.buckets[0].minute, "2024-03-01T10:00Z")

    def test_top_errors_ranked_by_count_then_name(self) -> None:
        events = [
            ev(level="ERROR", service="api", message="timeout"),
            ev(level="CRITICAL", service="api", message="timeout"),
            ev(level="ERROR", service="api", message="disk full"),
            ev(level="ERROR", service="web", message="disk full"),
            ev(level="WARNING", service="api", message="slow"),
            ev(level="INFO", service="api", message="ok"),
        ]
        report = rollup_events(events)
        self.assertEqual(
            report.top_errors,
            (
                ErrorSummary("api", "timeout", 2),
                ErrorSummary("api", "disk full", 1),
                ErrorSummary("web", "disk full", 1),
            ),
        )

    def test_top_errors_limited_by_top_n(self) -> None:
        events = [ev(level="ERROR", message=f"m{i}") for i in range(5)]
        self.assertEqual(len(rollup_events(events, top_n=2).top_errors), 2)

    def test_top_n_zero_gives_no_error_summaries_but_keeps_counts(self) -> None:
        report = rollup_events([ev(level="ERROR")], top_n=0)
        self.assertEqual(report.top_errors, ())
        self.assertEqual(report.total, 1)

    def test_top_n_larger_than_available_returns_all(self) -> None:
        report = rollup_events([ev(level="ERROR", message="x")], top_n=1000)
        self.assertEqual(report.top_errors, (ErrorSummary("api", "x", 1),))

    def test_no_error_events_means_no_top_errors(self) -> None:
        self.assertEqual(rollup_events([ev(level="INFO")]).top_errors, ())

    def test_top_n_must_be_non_negative_int(self) -> None:
        with self.assertRaises(ValueError):
            rollup_events([], top_n=-1)
        for value in (True, 2.0, "3", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rollup_events([], top_n=value)

    def test_events_must_be_iterable_not_text(self) -> None:
        for value in ("abc", b"abc", 5, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rollup_events(value)

    def test_events_must_contain_log_events(self) -> None:
        with self.assertRaises(TypeError):
            rollup_events([ev(), {"level": "INFO"}])

    def test_identical_input_gives_equal_report(self) -> None:
        events = [ev(level="ERROR", message="a"), ev(service="web")]
        self.assertEqual(rollup_events(events), rollup_events(list(events)))


class TestRollupLines(unittest.TestCase):
    def test_empty_iterable_gives_empty_report(self) -> None:
        self.assertEqual(rollup_lines([]), RollupReport(total=0))

    def test_blank_lines_are_skipped(self) -> None:
        report = rollup_lines(["", "   \t", line()])
        self.assertEqual(report.total, 1)

    def test_error_line_number_counts_blank_lines(self) -> None:
        with self.assertRaises(LogRollupError) as ctx:
            rollup_lines(["", line(), "{bad"])
        self.assertIn("line 3", str(ctx.exception))

    def test_malformed_line_fails_whole_rollup(self) -> None:
        with self.assertRaises(LogRollupError):
            rollup_lines([line(), line(level="NOPE")])

    def test_end_to_end_report(self) -> None:
        lines = [
            line(ts="2024-03-01T10:00:01Z", level="ERROR", service="api", message="boom"),
            line(ts="2024-03-01T10:00:02Z", level="INFO", service="api"),
            line(ts="2024-03-01T10:01:00Z", level="CRITICAL", service="db", message="boom"),
        ]
        report = rollup_lines(lines, top_n=1)
        self.assertEqual(report.total, 3)
        self.assertEqual(
            report.by_level,
            (LevelCount("INFO", 1), LevelCount("ERROR", 1), LevelCount("CRITICAL", 1)),
        )
        self.assertEqual(report.by_service, (ServiceCount("api", 2), ServiceCount("db", 1)))
        self.assertEqual(report.top_errors, (ErrorSummary("api", "boom", 1),))

    def test_top_n_validated_before_consuming_input(self) -> None:
        with self.assertRaises(TypeError):
            rollup_lines([line()], top_n=False)
        with self.assertRaises(ValueError):
            rollup_lines([line()], top_n=-2)

    def test_lines_must_be_iterable_not_text(self) -> None:
        for value in ("abc", b"abc", 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rollup_lines(value)

    def test_lines_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            rollup_lines([line(), b"{}"])

    def test_error_message_does_not_echo_value(self) -> None:
        secret_like = "tok" + "en-" + "xyz"
        with self.assertRaises(LogRollupError) as ctx:
            rollup_lines([line(level=secret_like)])
        self.assertNotIn(secret_like, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
