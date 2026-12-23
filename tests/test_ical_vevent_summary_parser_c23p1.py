from __future__ import annotations

from datetime import datetime, timezone

import pytest

from repo_ready.ical_vevent_summary_parser_c23p1 import (
    VEvent,
    parse_vevents,
    unfold_lines,
)

UTC = timezone.utc


def _cal(*body: str, eol: str = "\r\n") -> str:
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", *body, "END:VCALENDAR"]
    return eol.join(lines) + eol


def _event(*props: str, eol: str = "\r\n") -> str:
    return _cal("BEGIN:VEVENT", *props, "END:VEVENT", eol=eol)


# --- unfold_lines -----------------------------------------------------------


def test_unfold_joins_space_and_tab_continuations() -> None:
    text = "SUMMARY:Hello\r\n  world\r\n\t again\r\nUID:1\r\n"
    assert unfold_lines(text) == ["SUMMARY:Hello world again", "UID:1"]


def test_unfold_accepts_bare_lf() -> None:
    assert unfold_lines("A:1\n B\n") == ["A:1B"]


def test_unfold_drops_blank_lines_and_keeps_order() -> None:
    assert unfold_lines("A:1\r\n\r\nB:2\r\n\r\n") == ["A:1", "B:2"]


def test_unfold_empty_string_gives_no_lines() -> None:
    assert unfold_lines("") == []


def test_unfold_continuation_with_only_whitespace_appends_nothing() -> None:
    assert unfold_lines("A:x\r\n \r\n") == ["A:x"]


def test_unfold_rejects_leading_continuation() -> None:
    with pytest.raises(ValueError, match="preceding content line"):
        unfold_lines(" orphan\r\nA:1")


def test_unfold_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        unfold_lines(b"A:1")  # type: ignore[arg-type]


# --- happy paths ------------------------------------------------------------


def test_basic_utc_event() -> None:
    text = _event(
        "UID:abc-1",
        "SUMMARY:Standup",
        "DTSTART:20260105T090000Z",
        "DTEND:20260105T093000Z",
    )
    assert parse_vevents(text) == [
        VEvent(
            uid="abc-1",
            summary="Standup",
            dtstart=datetime(2026, 1, 5, 9, 0, tzinfo=UTC),
            dtend=datetime(2026, 1, 5, 9, 30, tzinfo=UTC),
        )
    ]


def test_multiple_events_keep_document_order() -> None:
    text = _cal(
        "BEGIN:VEVENT", "UID:first", "DTSTART:20260101T000000Z", "END:VEVENT",
        "BEGIN:VEVENT", "UID:second", "DTSTART:20260102T000000Z", "END:VEVENT",
    )
    events = parse_vevents(text)
    assert [e.uid for e in events] == ["first", "second"]


def test_no_events_returns_empty_list() -> None:
    assert parse_vevents(_cal()) == []


def test_empty_text_returns_empty_list() -> None:
    assert parse_vevents("") == []


def test_lowercase_property_and_component_names_are_accepted() -> None:
    text = (
        "begin:vevent\r\nuid:low\r\nsummary:Quiet\r\n"
        "dtstart:20260101T100000Z\r\nend:vevent\r\n"
    )
    event = parse_vevents(text)[0]
    assert event.uid == "low"
    assert event.summary == "Quiet"


def test_line_folding_inside_summary_and_uid() -> None:
    text = _event(
        "UID:very-long-",
        " id-value",
        "SUMMARY:Planning",
        "  meeting with a long",
        "  title",
        "DTSTART:20260101T100000Z",
    )
    event = parse_vevents(text)[0]
    assert event.uid == "very-long-id-value"
    assert event.summary == "Planning meeting with a long title"


def test_folded_datetime_value_is_unfolded_before_parsing() -> None:
    text = _event("UID:f", "DTSTART:2026010", " 1T120000Z")
    assert parse_vevents(text)[0].dtstart == datetime(2026, 1, 1, 12, tzinfo=UTC)


def test_lf_only_document_parses() -> None:
    text = _event("UID:lf", "DTSTART:20260101T100000Z", eol="\n")
    assert parse_vevents(text)[0].uid == "lf"


def test_summary_text_unescaping() -> None:
    text = _event(
        "UID:esc",
        r"SUMMARY:a\, b\; c\\d\nline2\Nline3",
        "DTSTART:20260101T100000Z",
    )
    assert parse_vevents(text)[0].summary == "a, b; c\\d\nline2\nline3"


def test_trailing_lone_backslash_is_kept() -> None:
    text = _event("UID:bs", "SUMMARY:end\\", "DTSTART:20260101T100000Z")
    assert parse_vevents(text)[0].summary == "end\\"


def test_missing_summary_is_none() -> None:
    event = parse_vevents(_event("UID:x", "DTSTART:20260101T100000Z"))[0]
    assert event.summary is None


def test_missing_dtend_is_none() -> None:
    event = parse_vevents(_event("UID:x", "DTSTART:20260101T100000Z"))[0]
    assert event.dtend is None


def test_empty_summary_is_empty_string_not_none() -> None:
    event = parse_vevents(
        _event("UID:x", "SUMMARY:", "DTSTART:20260101T100000Z")
    )[0]
    assert event.summary == ""


def test_floating_time_is_treated_as_utc() -> None:
    event = parse_vevents(_event("UID:x", "DTSTART:20260301T083000"))[0]
    assert event.dtstart == datetime(2026, 3, 1, 8, 30, tzinfo=UTC)


def test_tzid_is_converted_to_utc() -> None:
    text = _event(
        "UID:tz",
        "DTSTART;TZID=America/New_York:20260115T090000",
        "DTEND;TZID=America/New_York:20260115T100000",
    )
    event = parse_vevents(text)[0]
    assert event.dtstart == datetime(2026, 1, 15, 14, 0, tzinfo=UTC)
    assert event.dtend == datetime(2026, 1, 15, 15, 0, tzinfo=UTC)


def test_tzid_respects_daylight_saving_time() -> None:
    text = _event(
        "UID:dst",
        "DTSTART;TZID=America/New_York:20260715T090000",
    )
    assert parse_vevents(text)[0].dtstart == datetime(2026, 7, 15, 13, tzinfo=UTC)


def test_tzid_quoted_parameter_value() -> None:
    text = _event("UID:q", 'DTSTART;TZID="Europe/Berlin":20260101T120000')
    assert parse_vevents(text)[0].dtstart == datetime(2026, 1, 1, 11, tzinfo=UTC)


def test_tzid_with_colon_inside_quotes_does_not_split_property() -> None:
    text = _event("UID:qc", 'DTSTART;X-LABEL="a:b";TZID=UTC:20260101T120000')
    assert parse_vevents(text)[0].dtstart == datetime(2026, 1, 1, 12, tzinfo=UTC)


def test_all_day_date_value_is_midnight_utc() -> None:
    text = _event(
        "UID:day",
        "DTSTART;VALUE=DATE:20260201",
        "DTEND;VALUE=DATE:20260202",
    )
    event = parse_vevents(text)[0]
    assert event.dtstart == datetime(2026, 2, 1, tzinfo=UTC)
    assert event.dtend == datetime(2026, 2, 2, tzinfo=UTC)


def test_bare_date_without_value_param_is_accepted() -> None:
    event = parse_vevents(_event("UID:d", "DTSTART:20260201"))[0]
    assert event.dtstart == datetime(2026, 2, 1, tzinfo=UTC)


def test_all_day_with_tzid_is_midnight_in_zone() -> None:
    text = _event("UID:dz", "DTSTART;TZID=Asia/Tokyo;VALUE=DATE:20260201")
    assert parse_vevents(text)[0].dtstart == datetime(2026, 1, 31, 15, tzinfo=UTC)


def test_dtend_equal_to_dtstart_is_allowed() -> None:
    text = _event(
        "UID:zero",
        "DTSTART:20260101T100000Z",
        "DTEND:20260101T100000Z",
    )
    event = parse_vevents(text)[0]
    assert event.dtend == event.dtstart


def test_property_order_does_not_matter() -> None:
    text = _event(
        "DTEND:20260101T110000Z",
        "SUMMARY:Reversed",
        "DTSTART:20260101T100000Z",
        "UID:rev",
    )
    event = parse_vevents(text)[0]
    assert (event.uid, event.summary) == ("rev", "Reversed")
    assert event.dtend == datetime(2026, 1, 1, 11, tzinfo=UTC)


def test_unrelated_properties_are_ignored() -> None:
    text = _event(
        "UID:u",
        "DTSTART:20260101T100000Z",
        "DESCRIPTION:ignored",
        "ORGANIZER;CN=Bob:mailto:bob@example.com",
        "RRULE:FREQ=DAILY",
    )
    event = parse_vevents(text)[0]
    assert event.uid == "u"


def test_valarm_inside_vevent_does_not_leak_summary() -> None:
    text = _event(
        "UID:alarm",
        "SUMMARY:Real",
        "DTSTART:20260101T100000Z",
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        "SUMMARY:Alarm text",
        "UID:alarm-inner",
        "DTSTART:20250101T000000Z",
        "TRIGGER:-PT15M",
        "END:VALARM",
    )
    event = parse_vevents(text)[0]
    assert event.uid == "alarm"
    assert event.summary == "Real"
    assert event.dtstart == datetime(2026, 1, 1, 10, tzinfo=UTC)


def test_nested_component_with_nested_end_inside_vevent() -> None:
    text = _event(
        "UID:deep",
        "DTSTART:20260101T100000Z",
        "BEGIN:VALARM",
        "BEGIN:X-INNER",
        "SUMMARY:hidden",
        "END:X-INNER",
        "SUMMARY:after",
        "END:VALARM",
        "SUMMARY:outer",
    )
    assert parse_vevents(text)[0].summary == "outer"


def test_content_outside_vevent_is_ignored() -> None:
    text = (
        "BEGIN:VCALENDAR\r\nSUMMARY:calendar-level\r\nUID:cal\r\n"
        "BEGIN:VTODO\r\nUID:todo\r\nEND:VTODO\r\n"
        "BEGIN:VEVENT\r\nUID:e\r\nDTSTART:20260101T100000Z\r\nEND:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events = parse_vevents(text)
    assert [e.uid for e in events] == ["e"]
    assert events[0].summary is None


def test_events_are_frozen_dataclasses() -> None:
    event = parse_vevents(_event("UID:x", "DTSTART:20260101T100000Z"))[0]
    with pytest.raises(AttributeError):
        event.uid = "other"  # type: ignore[misc]


def test_output_is_deterministic() -> None:
    text = _event("UID:det", "SUMMARY:Same", "DTSTART:20260101T100000Z")
    assert parse_vevents(text) == parse_vevents(text)


# --- error paths ------------------------------------------------------------


def test_rejects_non_string_input() -> None:
    with pytest.raises(TypeError):
        parse_vevents(None)  # type: ignore[arg-type]


def test_unterminated_vevent() -> None:
    text = "BEGIN:VEVENT\r\nUID:x\r\nDTSTART:20260101T100000Z\r\n"
    with pytest.raises(ValueError, match="unterminated VEVENT"):
        parse_vevents(text)


def test_unterminated_vevent_with_open_nested_component() -> None:
    text = "BEGIN:VEVENT\r\nUID:x\r\nBEGIN:VALARM\r\nEND:VEVENT\r\n"
    with pytest.raises(ValueError, match="unterminated VEVENT"):
        parse_vevents(text)


def test_end_vevent_without_begin() -> None:
    with pytest.raises(ValueError, match="without matching BEGIN"):
        parse_vevents("END:VEVENT\r\n")


def test_mismatched_end_inside_vevent() -> None:
    text = "BEGIN:VEVENT\r\nUID:x\r\nDTSTART:20260101T100000Z\r\nEND:VCALENDAR\r\n"
    with pytest.raises(ValueError, match="does not match"):
        parse_vevents(text)


def test_nested_vevent_is_rejected() -> None:
    text = (
        "BEGIN:VEVENT\r\nBEGIN:VEVENT\r\nUID:x\r\n"
        "END:VEVENT\r\nEND:VEVENT\r\n"
    )
    with pytest.raises(ValueError, match="nested VEVENT"):
        parse_vevents(text)


def test_missing_uid() -> None:
    with pytest.raises(ValueError, match="missing UID"):
        parse_vevents(_event("DTSTART:20260101T100000Z"))


def test_empty_uid() -> None:
    with pytest.raises(ValueError, match="UID must not be empty"):
        parse_vevents(_event("UID:", "DTSTART:20260101T100000Z"))


def test_missing_dtstart() -> None:
    with pytest.raises(ValueError, match="missing DTSTART"):
        parse_vevents(_event("UID:x", "DTEND:20260101T100000Z"))


def test_duplicate_uid_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate UID"):
        parse_vevents(
            _event("UID:a", "UID:b", "DTSTART:20260101T100000Z")
        )


def test_duplicate_dtstart_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate DTSTART"):
        parse_vevents(
            _event(
                "UID:a",
                "DTSTART:20260101T100000Z",
                "DTSTART:20260101T110000Z",
            )
        )


def test_duplicate_summary_and_dtend_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate SUMMARY"):
        parse_vevents(
            _event("UID:a", "SUMMARY:x", "SUMMARY:y", "DTSTART:20260101T100000Z")
        )
    with pytest.raises(ValueError, match="duplicate DTEND"):
        parse_vevents(
            _event(
                "UID:a",
                "DTSTART:20260101T100000Z",
                "DTEND:20260101T100000Z",
                "DTEND:20260101T100000Z",
            )
        )


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-01T10:00:00Z",
        "20261301T100000Z",
        "20260230T100000Z",
        "20260101T250000Z",
        "20260101T100000ZZ",
        "20260101T1000",
        "garbage",
        "",
    ],
)
def test_invalid_datetime_values(value: str) -> None:
    with pytest.raises(ValueError, match="invalid DTSTART"):
        parse_vevents(_event("UID:x", f"DTSTART:{value}"))


def test_invalid_dtend_value() -> None:
    with pytest.raises(ValueError, match="invalid DTEND"):
        parse_vevents(
            _event("UID:x", "DTSTART:20260101T100000Z", "DTEND:nope")
        )


def test_unknown_tzid_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown TZID"):
        parse_vevents(_event("UID:x", "DTSTART;TZID=Mars/Olympus:20260101T100000"))


def test_absolute_path_tzid_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown TZID"):
        parse_vevents(_event("UID:x", "DTSTART;TZID=/etc/localtime:20260101T100000"))


def test_z_combined_with_tzid_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not combine"):
        parse_vevents(
            _event("UID:x", "DTSTART;TZID=Europe/Paris:20260101T100000Z")
        )


def test_unsupported_value_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported VALUE=PERIOD"):
        parse_vevents(_event("UID:x", "DTSTART;VALUE=PERIOD:20260101T100000Z"))


def test_dtend_before_dtstart_is_rejected() -> None:
    with pytest.raises(ValueError, match="DTEND is before DTSTART"):
        parse_vevents(
            _event(
                "UID:late",
                "DTSTART:20260101T100000Z",
                "DTEND:20251231T100000Z",
            )
        )


def test_continuation_before_any_line_is_rejected() -> None:
    with pytest.raises(ValueError, match="preceding content line"):
        parse_vevents(" BEGIN:VEVENT\r\n")


def test_content_line_without_colon_is_rejected() -> None:
    text = "BEGIN:VEVENT\r\nUID x\r\nEND:VEVENT\r\n"
    with pytest.raises(ValueError, match="no ':' separator"):
        parse_vevents(text)


def test_content_line_with_empty_name_is_rejected() -> None:
    text = "BEGIN:VEVENT\r\n:value\r\nEND:VEVENT\r\n"
    with pytest.raises(ValueError, match="empty property name"):
        parse_vevents(text)


def test_malformed_parameter_is_rejected() -> None:
    text = _event("UID:x", "DTSTART;TZID:20260101T100000Z")
    with pytest.raises(ValueError, match="malformed parameter"):
        parse_vevents(text)


def test_malformed_parameter_with_empty_key_is_rejected() -> None:
    text = _event("UID:x", "DTSTART;=UTC:20260101T100000Z")
    with pytest.raises(ValueError, match="malformed parameter"):
        parse_vevents(text)
