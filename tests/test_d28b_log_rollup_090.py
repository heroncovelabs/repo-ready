from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.d28b_log_rollup_090 import (
    DEFAULT_TOP_N,
    ErrorSummary,
    LogEvent,
    LogRollup,
    LogRollupError,
    RollupEntry,
    parse_event_line,
    parse_jsonl,
    rollup_events,
    rollup_jsonl,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)


def line(
    timestamp: str = "2024-01-02T03:04:05Z",
    level: str = "INFO",
    service: str = "api",
    message: str | None = None,
) -> str:
    record: dict[str, object] = {
        "timestamp": timestamp,
        "level": level,
        "service": service,
    }
    if message is not None:
        record["message"] = message
    return json.dumps(record)


def event(
    minute_offset: int = 0,
    level: str = "INFO",
    service: str = "api",
    message: str = "",
) -> LogEvent:
    return LogEvent(
        timestamp=T0 + timedelta(minutes=minute_offset),
        level=level,
        service=service,
        message=message,
    )


# --- LogEvent validation -------------------------------------------------


def test_log_event_defaults_message_and_normalizes_level() -> None:
    ev = LogEvent(timestamp=T0, level="warning", service="api")
    assert ev.level == "WARNING"
    assert ev.message == ""


def test_log_event_converts_timestamp_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    ev = LogEvent(timestamp=datetime(2024, 1, 2, 5, 0, tzinfo=plus_two), level="INFO", service="a")
    assert ev.timestamp == datetime(2024, 1, 2, 3, 0, tzinfo=UTC)
    assert ev.timestamp.tzinfo is UTC


def test_log_event_is_frozen() -> None:
    ev = event()
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.level = "ERROR"  # type: ignore[misc]


def test_log_event_rejects_naive_timestamp() -> None:
    with pytest.raises(LogRollupError, match="must include a timezone"):
        LogEvent(timestamp=datetime(2024, 1, 1), level="INFO", service="a")


def test_log_event_rejects_non_datetime_timestamp() -> None:
    with pytest.raises(TypeError, match="timestamp"):
        LogEvent(timestamp="2024-01-01T00:00:00Z", level="INFO", service="a")  # type: ignore[arg-type]


def test_log_event_rejects_unknown_level() -> None:
    with pytest.raises(LogRollupError, match="level"):
        LogEvent(timestamp=T0, level="TRACE", service="a")


def test_log_event_rejects_non_string_level() -> None:
    with pytest.raises(TypeError, match="level"):
        LogEvent(timestamp=T0, level=["INFO"], service="a")  # type: ignore[arg-type]


def test_log_event_rejects_empty_service() -> None:
    with pytest.raises(LogRollupError, match="service"):
        LogEvent(timestamp=T0, level="INFO", service="   ")


def test_log_event_rejects_non_string_service() -> None:
    with pytest.raises(TypeError, match="service"):
        LogEvent(timestamp=T0, level="INFO", service=None)  # type: ignore[arg-type]


def test_log_event_rejects_non_string_message() -> None:
    with pytest.raises(TypeError, match="message"):
        LogEvent(timestamp=T0, level="INFO", service="a", message=3)  # type: ignore[arg-type]


# --- parse_event_line ----------------------------------------------------


def test_parse_event_line_happy_path() -> None:
    ev = parse_event_line(line(level="error", service="db", message="boom"))
    assert ev == LogEvent(timestamp=T0, level="ERROR", service="db", message="boom")


def test_parse_event_line_accepts_offset_timestamp() -> None:
    ev = parse_event_line(line(timestamp="2024-01-02T05:04:05+02:00"))
    assert ev.timestamp == T0


def test_parse_event_line_accepts_fractional_seconds() -> None:
    ev = parse_event_line(line(timestamp="2024-01-02T03:04:05.250000Z"))
    assert ev.timestamp == T0 + timedelta(microseconds=250000)


def test_parse_event_line_rejects_invalid_json() -> None:
    with pytest.raises(LogRollupError, match="line 7: invalid JSON"):
        parse_event_line("{not json", 7)


@pytest.mark.parametrize("payload", ["[]", "\"text\"", "42", "null"])
def test_parse_event_line_rejects_non_object(payload: str) -> None:
    with pytest.raises(LogRollupError, match="expected a JSON object"):
        parse_event_line(payload)


@pytest.mark.parametrize("missing", ["timestamp", "level", "service"])
def test_parse_event_line_rejects_missing_required_field(missing: str) -> None:
    record = json.loads(line())
    del record[missing]
    with pytest.raises(LogRollupError, match=f"missing field '{missing}'"):
        parse_event_line(json.dumps(record))


def test_parse_event_line_rejects_naive_timestamp_with_line_number() -> None:
    with pytest.raises(LogRollupError, match="line 3: timestamp must include a timezone"):
        parse_event_line(line(timestamp="2024-01-02T03:04:05"), 3)


def test_parse_event_line_rejects_bad_timestamp() -> None:
    with pytest.raises(LogRollupError, match="not an ISO 8601"):
        parse_event_line(line(timestamp="yesterday"))


def test_parse_event_line_rejects_timestamp_outside_utc_range() -> None:
    with pytest.raises(LogRollupError, match="outside the supported range"):
        parse_event_line(line(timestamp="0001-01-01T00:00:00+01:00"))


def test_log_event_rejects_timestamp_outside_utc_range() -> None:
    edge = datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(LogRollupError, match="outside the supported range"):
        LogEvent(timestamp=edge, level="INFO", service="a")


def test_parse_event_line_rejects_deeply_nested_json() -> None:
    with pytest.raises(LogRollupError, match="invalid JSON"):
        parse_event_line("[" * 100000)


def test_parse_event_line_rejects_empty_timestamp() -> None:
    with pytest.raises(LogRollupError, match="must not be empty"):
        parse_event_line(line(timestamp="  "))


@pytest.mark.parametrize("field_name,value", [("timestamp", 1704164645), ("level", None), ("service", ["api"])])
def test_parse_event_line_rejects_wrong_type_fields(field_name: str, value: object) -> None:
    record = json.loads(line())
    record[field_name] = value
    with pytest.raises(TypeError, match="line 2"):
        parse_event_line(json.dumps(record), 2)


def test_parse_event_line_rejects_non_string_message() -> None:
    record = json.loads(line())
    record["message"] = {"code": 1}
    with pytest.raises(TypeError, match="message"):
        parse_event_line(json.dumps(record))


def test_parse_event_line_rejects_non_string_input() -> None:
    with pytest.raises(TypeError, match="line"):
        parse_event_line(b"{}")  # type: ignore[arg-type]


def test_parse_event_line_rejects_bool_line_number() -> None:
    with pytest.raises(TypeError, match="line_number"):
        parse_event_line(line(), True)  # type: ignore[arg-type]


def test_parse_event_line_rejects_unknown_level_with_line_number() -> None:
    with pytest.raises(LogRollupError, match="line 4: level must be one of"):
        parse_event_line(line(level="FATAL"), 4)


# --- parse_jsonl ---------------------------------------------------------


def test_parse_jsonl_empty_text_gives_no_events() -> None:
    assert parse_jsonl("") == []


def test_parse_jsonl_empty_iterable_gives_no_events() -> None:
    assert parse_jsonl([]) == []


def test_parse_jsonl_skips_blank_lines_and_keeps_order() -> None:
    text = "\n".join([line(message="a"), "", "   ", line(message="b")]) + "\n"
    events = parse_jsonl(text)
    assert [e.message for e in events] == ["a", "b"]


def test_parse_jsonl_accepts_iterable_of_lines() -> None:
    events = parse_jsonl(iter([line(), line(level="ERROR")]))
    assert [e.level for e in events] == ["INFO", "ERROR"]


def test_parse_jsonl_error_reports_physical_line_number() -> None:
    text = line() + "\n\n" + "{broken" + "\n"
    with pytest.raises(LogRollupError, match="line 3: invalid JSON"):
        parse_jsonl(text)


def test_parse_jsonl_rejects_bytes() -> None:
    with pytest.raises(TypeError, match="bytes"):
        parse_jsonl(b"{}")  # type: ignore[arg-type]


def test_parse_jsonl_rejects_non_string_items() -> None:
    with pytest.raises(TypeError, match="line"):
        parse_jsonl([line(), 5])  # type: ignore[list-item]


# --- rollup_events -------------------------------------------------------


def test_rollup_empty_input() -> None:
    result = rollup_events([])
    assert result == LogRollup(total_events=0, entries=(), top_errors=())


def test_rollup_default_instance_is_empty() -> None:
    assert LogRollup() == rollup_events([])


def test_rollup_groups_by_minute_level_and_service() -> None:
    events = [
        event(0, "INFO", "api"),
        event(0, "INFO", "api"),
        event(0, "WARNING", "api"),
        event(0, "INFO", "db"),
        event(1, "INFO", "api"),
    ]
    result = rollup_events(events)
    assert result.total_events == 5
    assert result.entries == (
        RollupEntry(T0.replace(second=0), "INFO", "api", 2),
        RollupEntry(T0.replace(second=0), "INFO", "db", 1),
        RollupEntry(T0.replace(second=0), "WARNING", "api", 1),
        RollupEntry(T0.replace(second=0) + timedelta(minutes=1), "INFO", "api", 1),
    )


def test_rollup_truncates_seconds_and_microseconds_to_minute() -> None:
    ev_a = LogEvent(timestamp=T0.replace(second=59, microsecond=999999), level="INFO", service="a")
    ev_b = LogEvent(timestamp=T0.replace(second=0, microsecond=0), level="INFO", service="a")
    result = rollup_events([ev_a, ev_b])
    assert len(result.entries) == 1
    assert result.entries[0].count == 2
    assert result.entries[0].minute.second == 0
    assert result.entries[0].minute.microsecond == 0


def test_rollup_minute_boundary_splits_buckets() -> None:
    ev_a = LogEvent(timestamp=T0.replace(second=59), level="INFO", service="a")
    ev_b = LogEvent(timestamp=T0.replace(second=0) + timedelta(minutes=1), level="INFO", service="a")
    result = rollup_events([ev_a, ev_b])
    assert [e.count for e in result.entries] == [1, 1]


def test_rollup_entries_sorted_by_minute_then_severity_then_service() -> None:
    events = [
        event(1, "ERROR", "a"),
        event(0, "CRITICAL", "z"),
        event(0, "DEBUG", "z"),
        event(0, "DEBUG", "a"),
    ]
    result = rollup_events(events)
    keys = [(e.minute, e.level, e.service) for e in result.entries]
    assert keys == [
        (T0.replace(second=0), "DEBUG", "a"),
        (T0.replace(second=0), "DEBUG", "z"),
        (T0.replace(second=0), "CRITICAL", "z"),
        (T0.replace(second=0) + timedelta(minutes=1), "ERROR", "a"),
    ]


def test_rollup_is_independent_of_input_order() -> None:
    events = [event(i % 3, "ERROR", f"s{i % 2}", f"m{i % 4}") for i in range(12)]
    assert rollup_events(events) == rollup_events(list(reversed(events)))


def test_rollup_top_errors_counts_only_error_levels() -> None:
    events = [
        event(0, "INFO", "api", "ok"),
        event(0, "WARNING", "api", "slow"),
        event(0, "ERROR", "api", "boom"),
        event(0, "CRITICAL", "api", "boom"),
    ]
    result = rollup_events(events)
    assert result.top_errors == (ErrorSummary("api", "boom", 2),)


def test_rollup_top_errors_ranked_by_count_then_service_then_message() -> None:
    events = [
        event(0, "ERROR", "b", "x"),
        event(0, "ERROR", "a", "y"),
        event(0, "ERROR", "a", "x"),
        event(0, "ERROR", "a", "x"),
        event(0, "ERROR", "b", "x"),
        event(0, "ERROR", "a", "y"),
    ]
    result = rollup_events(events)
    assert result.top_errors == (
        ErrorSummary("a", "x", 2),
        ErrorSummary("a", "y", 2),
        ErrorSummary("b", "x", 2),
    )


def test_rollup_top_n_limits_error_summaries() -> None:
    events = [event(0, "ERROR", "api", f"m{i}") for i in range(10)]
    assert len(rollup_events(events, top_n=3).top_errors) == 3


def test_rollup_top_n_zero_gives_no_error_summaries() -> None:
    events = [event(0, "ERROR", "api", "boom")]
    result = rollup_events(events, top_n=0)
    assert result.top_errors == ()
    assert result.total_events == 1


def test_rollup_default_top_n_is_five() -> None:
    assert DEFAULT_TOP_N == 5
    events = [event(0, "ERROR", "api", f"m{i}") for i in range(9)]
    assert len(rollup_events(events).top_errors) == 5


def test_rollup_top_n_larger_than_distinct_errors() -> None:
    events = [event(0, "ERROR", "api", "only")]
    assert rollup_events(events, top_n=100).top_errors == (ErrorSummary("api", "only", 1),)


def test_rollup_accepts_generator() -> None:
    result = rollup_events(event(i) for i in range(3))
    assert result.total_events == 3


def test_rollup_result_is_frozen() -> None:
    result = rollup_events([event()])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.total_events = 9  # type: ignore[misc]


def test_rollup_rejects_text_as_events() -> None:
    with pytest.raises(TypeError, match="events"):
        rollup_events("not events")  # type: ignore[arg-type]


def test_rollup_rejects_bytes_as_events() -> None:
    with pytest.raises(TypeError, match="events"):
        rollup_events(b"x")  # type: ignore[arg-type]


def test_rollup_rejects_non_event_items() -> None:
    with pytest.raises(TypeError, match="LogEvent"):
        rollup_events([event(), {"level": "INFO"}])  # type: ignore[list-item]


def test_rollup_rejects_list_item_that_is_a_list() -> None:
    with pytest.raises(TypeError, match="LogEvent"):
        rollup_events([["nested"]])  # type: ignore[list-item]


def test_rollup_rejects_none_as_events() -> None:
    with pytest.raises(TypeError):
        rollup_events(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [1.0, "3", None, [1]])
def test_rollup_rejects_non_int_top_n(bad: object) -> None:
    with pytest.raises(TypeError, match="top_n"):
        rollup_events([], top_n=bad)  # type: ignore[arg-type]


def test_rollup_rejects_bool_top_n() -> None:
    with pytest.raises(TypeError, match="top_n"):
        rollup_events([], top_n=True)  # type: ignore[arg-type]


def test_rollup_rejects_negative_top_n() -> None:
    with pytest.raises(LogRollupError, match="top_n"):
        rollup_events([], top_n=-1)


def test_rollup_rejects_huge_top_n_without_overflow() -> None:
    events = [event(0, "ERROR", "api", "boom")]
    assert rollup_events(events, top_n=10**30).top_errors == (ErrorSummary("api", "boom", 1),)


# --- rollup_jsonl --------------------------------------------------------


def test_rollup_jsonl_end_to_end() -> None:
    text = "\n".join(
        [
            line("2024-01-02T03:04:01Z", "INFO", "api"),
            line("2024-01-02T03:04:30Z", "ERROR", "api", "timeout"),
            line("2024-01-02T03:05:00Z", "ERROR", "api", "timeout"),
            line("2024-01-02T03:05:10+00:00", "CRITICAL", "db", "disk full"),
        ]
    )
    result = rollup_jsonl(text)
    assert result.total_events == 4
    assert [(e.minute.minute, e.level, e.service, e.count) for e in result.entries] == [
        (4, "INFO", "api", 1),
        (4, "ERROR", "api", 1),
        (5, "ERROR", "api", 1),
        (5, "CRITICAL", "db", 1),
    ]
    assert result.top_errors == (
        ErrorSummary("api", "timeout", 2),
        ErrorSummary("db", "disk full", 1),
    )


def test_rollup_jsonl_empty_text() -> None:
    assert rollup_jsonl("") == LogRollup()


def test_rollup_jsonl_passes_top_n() -> None:
    text = "\n".join(line(level="ERROR", message=f"m{i}") for i in range(4))
    assert len(rollup_jsonl(text, top_n=2).top_errors) == 2


def test_rollup_jsonl_propagates_malformed_line() -> None:
    with pytest.raises(LogRollupError, match="line 2"):
        rollup_jsonl(line() + "\n" + line(level="NOPE"))


def test_rollup_jsonl_rejects_bad_top_n_before_parsing() -> None:
    with pytest.raises(TypeError, match="top_n"):
        rollup_jsonl("", top_n="5")  # type: ignore[arg-type]


def test_error_summary_and_entry_are_frozen_value_objects() -> None:
    assert ErrorSummary("a", "b", 1) == ErrorSummary("a", "b", 1)
    assert RollupEntry(T0, "INFO", "a", 1) != RollupEntry(T0, "INFO", "a", 2)
