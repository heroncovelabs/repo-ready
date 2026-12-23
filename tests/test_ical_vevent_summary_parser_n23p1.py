from datetime import datetime, timezone

import pytest

from repo_ready.ical_vevent_summary_parser_n23p1 import (
    ICalParseError,
    VEventSummary,
    parse_vevents,
    unfold_lines,
)

UTC = timezone.utc


def _cal(*event_lines: str) -> str:
    body = "\r\n".join(event_lines)
    return f"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n{body}\r\nEND:VCALENDAR\r\n"


def _event(*lines: str) -> str:
    return _cal("BEGIN:VEVENT", *lines, "END:VEVENT")


# --- unfold_lines -----------------------------------------------------------


def test_unfold_joins_space_and_tab_continuations() -> None:
    text = "SUMMARY:hello\r\n  world\r\n\t again\r\nUID:x"
    assert unfold_lines(text) == ["SUMMARY:hello world again", "UID:x"]


def test_unfold_accepts_lf_only_line_breaks() -> None:
    assert unfold_lines("A:1\nB:2\n") == ["A:1", "B:2", ""]


def test_unfold_keeps_blank_lines_and_empty_input() -> None:
    assert unfold_lines("") == [""]
    assert unfold_lines("A:1\n\nB:2") == ["A:1", "", "B:2"]


def test_unfold_only_removes_one_leading_whitespace_char() -> None:
    assert unfold_lines("A:x\r\n   y") == ["A:x  y"]


def test_unfold_continuation_without_previous_line_is_error() -> None:
    with pytest.raises(ICalParseError, match="preceding line"):
        unfold_lines(" leading")


def test_unfold_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        unfold_lines(b"A:1")  # type: ignore[arg-type]


# --- happy paths ------------------------------------------------------------


def test_basic_event_with_utc_times() -> None:
    text = _event(
        "UID:abc-1@example.com",
        "SUMMARY:Team sync",
        "DTSTART:20260105T090000Z",
        "DTEND:20260105T100000Z",
    )
    assert parse_vevents(text) == [
        VEventSummary(
            uid="abc-1@example.com",
            summary="Team sync",
            dtstart=datetime(2026, 1, 5, 9, 0, tzinfo=UTC),
            dtend=datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
        )
    ]


def test_multiple_events_are_returned_in_order() -> None:
    text = _cal(
        "BEGIN:VEVENT",
        "UID:first",
        "END:VEVENT",
        "BEGIN:VEVENT",
        "UID:second",
        "END:VEVENT",
    )
    uids = [event.uid for event in parse_vevents(text)]
    assert uids == ["first", "second"]


def test_no_events_returns_empty_list() -> None:
    assert parse_vevents("") == []
    assert parse_vevents(_cal()) == []


def test_missing_properties_are_none() -> None:
    event = parse_vevents(_event("UID:only-uid"))[0]
    assert event == VEventSummary(uid="only-uid", summary=None, dtstart=None, dtend=None)


def test_property_names_and_component_names_are_case_insensitive() -> None:
    text = "begin:vevent\r\nuid:low\r\nDtStart:20260101T000000Z\r\nend:vevent\r\n"
    event = parse_vevents(text)[0]
    assert event.uid == "low"
    assert event.dtstart == datetime(2026, 1, 1, tzinfo=UTC)


def test_folded_summary_is_unfolded() -> None:
    text = _event("SUMMARY:Quarterly plan", " ning review", "UID:u")
    assert parse_vevents(text)[0].summary == "Quarterly planning review"


def test_summary_text_unescaping() -> None:
    text = _event(r"SUMMARY:a\, b\; c\nline2\\end\Nmore")
    assert parse_vevents(text)[0].summary == "a, b; c\nline2\\end\nmore"


def test_unknown_text_escape_is_kept_verbatim() -> None:
    text = _event(r"SUMMARY:x\qy")
    assert parse_vevents(text)[0].summary == r"x\qy"


def test_uid_is_unescaped_too() -> None:
    assert parse_vevents(_event(r"UID:a\,b"))[0].uid == "a,b"


def test_value_may_contain_colons() -> None:
    text = _event("SUMMARY:Meet at 10:30: room 4", "UID:u")
    assert parse_vevents(text)[0].summary == "Meet at 10:30: room 4"


def test_empty_summary_and_uid_are_empty_strings() -> None:
    event = parse_vevents(_event("UID:", "SUMMARY:"))[0]
    assert event.uid == ""
    assert event.summary == ""


def test_property_parameters_are_ignored_for_text() -> None:
    text = _event('SUMMARY;LANGUAGE=en:Hi', 'UID;X-FOO="a:b":id')
    event = parse_vevents(text)[0]
    assert event.summary == "Hi"
    assert event.uid == "id"


def test_tzid_is_converted_to_utc() -> None:
    text = _event(
        "DTSTART;TZID=America/New_York:20260105T090000",
        "DTEND;TZID=\"Europe/Berlin\":20260105T100000",
    )
    event = parse_vevents(text)[0]
    assert event.dtstart == datetime(2026, 1, 5, 14, 0, tzinfo=UTC)
    assert event.dtend == datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def test_floating_time_is_treated_as_utc() -> None:
    event = parse_vevents(_event("DTSTART:20260301T120000"))[0]
    assert event.dtstart == datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def test_date_only_value_is_midnight_utc() -> None:
    text = _event("DTSTART;VALUE=DATE:20240229", "DTEND;VALUE=DATE:20240301")
    event = parse_vevents(text)[0]
    assert event.dtstart == datetime(2024, 2, 29, tzinfo=UTC)
    assert event.dtend == datetime(2024, 3, 1, tzinfo=UTC)


def test_lowercase_z_is_not_accepted() -> None:
    with pytest.raises(ICalParseError):
        parse_vevents(_event("DTSTART:20260101T000000z"))


def test_results_are_deterministic_and_timezone_aware() -> None:
    text = _event("DTSTART:20260101T000000Z", "DTEND:20260101T010000Z")
    first = parse_vevents(text)
    second = parse_vevents(text)
    assert first == second
    assert first[0].dtstart is not None and first[0].dtstart.tzinfo is not None


def test_leap_day_is_valid() -> None:
    event = parse_vevents(_event("DTSTART:20240229T235959Z"))[0]
    assert event.dtstart == datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC)


def test_lf_only_input_is_parsed() -> None:
    text = "BEGIN:VEVENT\nUID:lf\nDTSTART:20260101T000000Z\nEND:VEVENT\n"
    assert parse_vevents(text)[0].uid == "lf"


# --- nesting and ignored components ----------------------------------------


def test_valarm_summary_does_not_override_event_summary() -> None:
    text = _cal(
        "BEGIN:VEVENT",
        "UID:ev",
        "SUMMARY:Real title",
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        "SUMMARY:Alarm text",
        "TRIGGER:-PT15M",
        "END:VALARM",
        "END:VEVENT",
    )
    event = parse_vevents(text)[0]
    assert event.summary == "Real title"


def test_valarm_summary_alone_is_not_taken_as_event_summary() -> None:
    text = _cal(
        "BEGIN:VEVENT",
        "UID:ev",
        "BEGIN:VALARM",
        "SUMMARY:Alarm only",
        "END:VALARM",
        "END:VEVENT",
    )
    assert parse_vevents(text)[0].summary is None


def test_properties_outside_vevent_are_ignored() -> None:
    text = "UID:calendar-level\r\nSUMMARY:cal\r\n" + _event("UID:inner")
    event = parse_vevents(text)[0]
    assert event.uid == "inner"
    assert event.summary is None


def test_non_vevent_components_are_ignored() -> None:
    text = (
        "BEGIN:VTODO\r\nUID:todo\r\nDTSTART:bogus\r\nEND:VTODO\r\n"
        + _event("UID:real")
    )
    assert [event.uid for event in parse_vevents(text)] == ["real"]


# --- error paths -----------------------------------------------------------


def test_rejects_non_string_input() -> None:
    with pytest.raises(TypeError):
        parse_vevents(None)  # type: ignore[arg-type]


def test_unterminated_vevent_is_error() -> None:
    with pytest.raises(ICalParseError, match="unterminated BEGIN:VEVENT"):
        parse_vevents("BEGIN:VEVENT\r\nUID:x\r\n")


def test_end_without_begin_is_error() -> None:
    with pytest.raises(ICalParseError, match="without BEGIN"):
        parse_vevents("END:VEVENT\r\n")


def test_mismatched_end_is_error() -> None:
    with pytest.raises(ICalParseError, match="does not match"):
        parse_vevents("BEGIN:VEVENT\r\nEND:VCALENDAR\r\n")


def test_nested_vevent_is_error() -> None:
    with pytest.raises(ICalParseError, match="nested"):
        parse_vevents("BEGIN:VEVENT\r\nBEGIN:VEVENT\r\nEND:VEVENT\r\nEND:VEVENT\r\n")


def test_unterminated_nested_component_is_error() -> None:
    text = "BEGIN:VEVENT\r\nBEGIN:VALARM\r\nEND:VEVENT\r\n"
    with pytest.raises(ICalParseError):
        parse_vevents(text)


def test_duplicate_uid_is_error() -> None:
    with pytest.raises(ICalParseError, match="duplicate UID"):
        parse_vevents(_event("UID:a", "UID:b"))


def test_duplicate_dtstart_is_error() -> None:
    with pytest.raises(ICalParseError, match="duplicate DTSTART"):
        parse_vevents(_event("DTSTART:20260101T000000Z", "DTSTART:20260102T000000Z"))


def test_content_line_without_colon_is_error() -> None:
    with pytest.raises(ICalParseError, match="missing ':'"):
        parse_vevents(_event("UID"))


def test_empty_property_name_is_error() -> None:
    with pytest.raises(ICalParseError, match="empty property name"):
        parse_vevents(_event(":value"))


def test_malformed_parameter_is_error() -> None:
    with pytest.raises(ICalParseError, match="malformed parameter"):
        parse_vevents(_event("DTSTART;TZID:20260101T000000Z"))


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-01T00:00:00Z",
        "20260101T0000Z",
        "20260101T",
        "20261301T000000Z",
        "20260230T000000Z",
        "20250229T000000Z",
        "20260101T240000Z",
        "20260101T236000Z",
        "20260101T000060Z",
        "20260101T000000Z ",
        "",
        "abc",
    ],
)
def test_invalid_datetime_values_are_error(value: str) -> None:
    with pytest.raises(ICalParseError, match="invalid DTSTART"):
        parse_vevents(_event(f"DTSTART:{value}"))


def test_invalid_dtend_is_error() -> None:
    with pytest.raises(ICalParseError, match="invalid DTEND"):
        parse_vevents(_event("DTEND:not-a-date"))


def test_unknown_tzid_is_error() -> None:
    with pytest.raises(ICalParseError, match="unknown TZID"):
        parse_vevents(_event("DTSTART;TZID=Mars/Olympus:20260101T000000"))


def test_malformed_tzid_path_is_error() -> None:
    with pytest.raises(ICalParseError, match="unknown TZID"):
        parse_vevents(_event('DTSTART;TZID="../etc/passwd":20260101T000000'))


def test_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        parse_vevents(_event("DTSTART:nope"))
