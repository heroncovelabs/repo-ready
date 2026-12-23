from datetime import datetime, timezone

import pytest

from repo_ready.ical_vevent_summary_parser_a23p1_d23m2_005 import (
    ContentLine,
    ICalParseError,
    VEventSummary,
    parse_content_line,
    parse_utc_datetime,
    parse_vevents,
    unescape_text,
    unfold_lines,
)


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def _calendar(*event_lines: str) -> str:
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", *event_lines, "END:VCALENDAR"]
    return "\r\n".join(lines) + "\r\n"


BASIC_EVENT = (
    "BEGIN:VEVENT",
    "UID:event-1@example.com",
    "SUMMARY:Team sync",
    "DTSTART:20240115T090000Z",
    "DTEND:20240115T100000Z",
    "END:VEVENT",
)


# --- unfold_lines -----------------------------------------------------------


def test_unfold_joins_space_and_tab_continuations() -> None:
    text = "SUMMARY:Long\r\n  title\r\n\tcontinued\r\nUID:x"
    assert unfold_lines(text) == ["SUMMARY:Long title" + "continued", "UID:x"]


def test_unfold_accepts_bare_lf() -> None:
    assert unfold_lines("A:1\nB:2\n 3") == ["A:1", "B:23"]


def test_unfold_rejects_leading_continuation() -> None:
    with pytest.raises(ICalParseError, match="continuation"):
        unfold_lines(" orphan\r\nUID:x")


def test_unfold_rejects_non_string() -> None:
    with pytest.raises(ICalParseError, match="expected str"):
        unfold_lines(b"BEGIN:VEVENT")  # type: ignore[arg-type]


# --- parse_content_line -----------------------------------------------------


def test_content_line_uppercases_name_and_params() -> None:
    assert parse_content_line("dtstart;value=DATE-TIME:20240101T000000Z") == ContentLine(
        name="DTSTART", params={"VALUE": "DATE-TIME"}, value="20240101T000000Z"
    )


def test_content_line_handles_quoted_param_with_colon_and_semicolon() -> None:
    line = 'SUMMARY;ALTREP="http://x.test/a;b":Meeting: planning'
    parsed = parse_content_line(line)
    assert parsed.params == {"ALTREP": "http://x.test/a;b"}
    assert parsed.value == "Meeting: planning"


def test_content_line_allows_empty_value() -> None:
    assert parse_content_line("SUMMARY:").value == ""


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("NO COLON HERE", "missing ':'"),
        ('SUMMARY;X="unterminated:value', "missing ':'"),
        ("BAD NAME:value", "invalid property name"),
        (":value", "invalid property name"),
        ("SUMMARY;NOVALUE:text", "invalid parameter"),
        ("SUMMARY;=x:text", "invalid parameter"),
    ],
)
def test_content_line_errors(line: str, message: str) -> None:
    with pytest.raises(ICalParseError, match=message):
        parse_content_line(line, 7)


def test_content_line_error_includes_line_number() -> None:
    with pytest.raises(ICalParseError, match="^line 7: "):
        parse_content_line("garbage", 7)


# --- parse_utc_datetime -----------------------------------------------------


def test_utc_datetime_happy_path() -> None:
    parsed = parse_utc_datetime("20240229T235959Z")
    assert parsed == _utc(2024, 2, 29, 23, 59, 59)
    assert parsed.tzinfo is timezone.utc


def test_utc_datetime_accepts_explicit_value_param() -> None:
    assert parse_utc_datetime("20240101T000000Z", {"VALUE": "date-time"}) == _utc(2024, 1, 1)


@pytest.mark.parametrize(
    "value",
    ["20240101T120000", "20240101", "2024-01-01T12:00:00Z", "20240101T1200Z", " 20240101T120000Z"],
)
def test_utc_datetime_rejects_non_utc_formats(value: str) -> None:
    with pytest.raises(ICalParseError, match="expected a UTC date-time"):
        parse_utc_datetime(value)


@pytest.mark.parametrize("value", ["20230229T120000Z", "20241301T000000Z", "20240101T246000Z"])
def test_utc_datetime_rejects_impossible_dates(value: str) -> None:
    with pytest.raises(ICalParseError, match="invalid date-time"):
        parse_utc_datetime(value)


def test_utc_datetime_rejects_tzid() -> None:
    with pytest.raises(ICalParseError, match="TZID"):
        parse_utc_datetime("20240101T120000", {"TZID": "Europe/Berlin"})


def test_utc_datetime_rejects_date_value() -> None:
    with pytest.raises(ICalParseError, match="VALUE=DATE"):
        parse_utc_datetime("20240101", {"VALUE": "DATE"})


# --- unescape_text ----------------------------------------------------------


def test_unescape_text_decodes_all_escapes() -> None:
    assert unescape_text(r"a\, b\; c\\d\ne\Nf") == "a, b; c\\d\ne\nf"


@pytest.mark.parametrize("value", [r"bad\x", "trailing\\"])
def test_unescape_text_rejects_invalid_escapes(value: str) -> None:
    with pytest.raises(ICalParseError, match="invalid text escape"):
        unescape_text(value)


# --- parse_vevents: happy paths ---------------------------------------------


def test_parse_single_event() -> None:
    assert parse_vevents(_calendar(*BASIC_EVENT)) == [
        VEventSummary(
            uid="event-1@example.com",
            summary="Team sync",
            dtstart=_utc(2024, 1, 15, 9),
            dtend=_utc(2024, 1, 15, 10),
        )
    ]


def test_parse_multiple_events_in_document_order() -> None:
    second = (
        "BEGIN:VEVENT",
        "UID:b",
        "DTSTART:20230101T000000Z",
        "END:VEVENT",
    )
    events = parse_vevents(_calendar(*BASIC_EVENT, *second))
    assert [event.uid for event in events] == ["event-1@example.com", "b"]


def test_parse_folded_summary_and_uid() -> None:
    text = _calendar(
        "BEGIN:VEVENT",
        "UID:very-long-",
        " identifier",
        "SUMMARY:Quarterly planning meeting with a very long title that",
        "  needs folding\\, really",
        "DTSTART:20240115T",
        "\t090000Z",
        "END:VEVENT",
    )
    (event,) = parse_vevents(text)
    assert event.uid == "very-long-identifier"
    assert event.summary == (
        "Quarterly planning meeting with a very long title that needs folding, really"
    )
    assert event.dtstart == _utc(2024, 1, 15, 9)


def test_parse_optional_fields_default_to_none() -> None:
    (event,) = parse_vevents(
        _calendar("BEGIN:VEVENT", "UID:x", "DTSTART:20240101T000000Z", "END:VEVENT")
    )
    assert event.summary is None
    assert event.dtend is None


def test_parse_is_case_insensitive_and_accepts_lf() -> None:
    text = "begin:vevent\nuid:x\nsummary:Hi\ndtstart:20240101T000000Z\nend:VEVENT\n"
    (event,) = parse_vevents(text)
    assert event == VEventSummary("x", "Hi", _utc(2024, 1, 1), None)


def test_parse_ignores_nested_component_properties_and_other_props() -> None:
    text = _calendar(
        "BEGIN:VEVENT",
        "UID:outer",
        "DESCRIPTION:ignored",
        "DTSTART:20240101T100000Z",
        "BEGIN:VALARM",
        "SUMMARY:alarm summary",
        "UID:alarm-uid",
        "END:VALARM",
        "SUMMARY:Event",
        "END:VEVENT",
    )
    (event,) = parse_vevents(text)
    assert event.uid == "outer"
    assert event.summary == "Event"


def test_parse_ignores_properties_outside_vevent_and_blank_lines() -> None:
    text = "UID:top\r\n\r\nBEGIN:VTODO\r\nUID:todo\r\nEND:VTODO\r\n" + _calendar(*BASIC_EVENT)
    assert [event.uid for event in parse_vevents(text)] == ["event-1@example.com"]


def test_parse_allows_zero_length_event() -> None:
    (event,) = parse_vevents(
        _calendar(
            "BEGIN:VEVENT",
            "UID:x",
            "DTSTART:20240101T000000Z",
            "DTEND:20240101T000000Z",
            "END:VEVENT",
        )
    )
    assert event.dtstart == event.dtend


def test_parse_returns_empty_list_without_events() -> None:
    assert parse_vevents(_calendar()) == []
    assert parse_vevents("") == []


def test_parse_is_deterministic() -> None:
    text = _calendar(*BASIC_EVENT)
    assert parse_vevents(text) == parse_vevents(text)


# --- parse_vevents: error paths ---------------------------------------------


def _event(*props: str) -> str:
    return _calendar("BEGIN:VEVENT", *props, "END:VEVENT")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_event("DTSTART:20240101T000000Z"), "missing required UID"),
        (_event("UID:x"), "missing required DTSTART"),
        (_event("UID:  ", "DTSTART:20240101T000000Z"), "empty UID"),
        (_event("UID:x", "UID:y", "DTSTART:20240101T000000Z"), "duplicate UID"),
        (_event("UID:x", "DTSTART:20240101T120000"), "expected a UTC date-time"),
        (_event("UID:x", "DTSTART;TZID=Europe/Paris:20240101T120000"), "TZID"),
        (_event("UID:x", "DTSTART;VALUE=DATE:20240101"), "VALUE=DATE"),
        (
            _event("UID:x", "DTSTART:20240101T000000Z", "DTEND:20240101T00000Z"),
            "expected a UTC date-time",
        ),
        (
            _event("UID:x", "DTSTART:20240102T000000Z", "DTEND:20240101T000000Z"),
            "DTEND is before DTSTART",
        ),
        (_event("UID:x", "SUMMARY:bad\\q", "DTSTART:20240101T000000Z"), "invalid text escape"),
        (_event("UID:x", "not a property"), "missing ':'"),
    ],
)
def test_parse_event_errors(text: str, message: str) -> None:
    with pytest.raises(ICalParseError, match=message):
        parse_vevents(text)


def test_parse_event_error_reports_event_start_line() -> None:
    with pytest.raises(ICalParseError, match="VEVENT starting at line 3"):
        parse_vevents(_event("DTSTART:20240101T000000Z"))


def test_parse_rejects_nested_vevent() -> None:
    text = _calendar("BEGIN:VEVENT", "UID:x", "BEGIN:VEVENT", "END:VEVENT", "END:VEVENT")
    with pytest.raises(ICalParseError, match="line 5: nested VEVENT"):
        parse_vevents(text)


def test_parse_rejects_unterminated_vevent() -> None:
    with pytest.raises(ICalParseError, match="unterminated component BEGIN:VEVENT"):
        parse_vevents("BEGIN:VEVENT\r\nUID:x\r\nDTSTART:20240101T000000Z\r\n")


@pytest.mark.parametrize(
    "text",
    [
        "END:VEVENT\r\n",
        "BEGIN:VEVENT\r\nEND:VALARM\r\n",
        "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nEND:VCALENDAR\r\n",
    ],
)
def test_parse_rejects_mismatched_end(text: str) -> None:
    with pytest.raises(ICalParseError, match="unexpected END"):
        parse_vevents(text)


def test_parse_rejects_non_string_input() -> None:
    with pytest.raises(ICalParseError, match="expected str"):
        parse_vevents(None)  # type: ignore[arg-type]


def test_parse_error_is_value_error() -> None:
    assert issubclass(ICalParseError, ValueError)
