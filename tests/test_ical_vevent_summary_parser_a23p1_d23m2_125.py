from __future__ import annotations

from datetime import datetime, timezone

import pytest

from repo_ready.ical_vevent_summary_parser_a23p1_d23m2_125 import (
    ICalParseError,
    VEventSummary,
    parse_ical_datetime,
    parse_vevent_summaries,
    unfold_lines,
)

UTC = timezone.utc


def _calendar(*vevents: str) -> str:
    body = "".join(vevents)
    return f"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n{body}END:VCALENDAR\r\n"


BASIC_EVENT = (
    "BEGIN:VEVENT\r\n"
    "UID:abc-123@example.com\r\n"
    "SUMMARY:Team sync\r\n"
    "DTSTART:20250102T090000Z\r\n"
    "DTEND:20250102T100000Z\r\n"
    "END:VEVENT\r\n"
)


# ---------- unfold_lines ----------


def test_unfold_lines_splits_lf_and_crlf() -> None:
    assert unfold_lines("A:1\nB:2\r\nC:3") == ["A:1", "B:2", "C:3"]


def test_unfold_lines_joins_space_and_tab_continuations() -> None:
    text = "SUMMARY:Hello\r\n  world\r\n\t again\r\nUID:x\r\n"
    assert unfold_lines(text) == ["SUMMARY:Hello world again", "UID:x"]


def test_unfold_lines_keeps_only_one_leading_whitespace_char() -> None:
    assert unfold_lines("DESC:a\r\n   b") == ["DESC:a  b"]


def test_unfold_lines_drops_empty_lines() -> None:
    assert unfold_lines("A:1\r\n\r\n\r\nB:2\r\n") == ["A:1", "B:2"]


def test_unfold_lines_empty_input_returns_empty_list() -> None:
    assert unfold_lines("") == []


def test_unfold_lines_rejects_leading_continuation() -> None:
    with pytest.raises(ICalParseError, match="continuation"):
        unfold_lines(" orphan")


def test_unfold_lines_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        unfold_lines(b"UID:x")  # type: ignore[arg-type]


# ---------- parse_ical_datetime ----------


def test_datetime_utc_designator() -> None:
    assert parse_ical_datetime("20250102T093045Z") == datetime(2025, 1, 2, 9, 30, 45, tzinfo=UTC)


def test_datetime_floating_is_treated_as_utc() -> None:
    assert parse_ical_datetime("20250102T093045") == datetime(2025, 1, 2, 9, 30, 45, tzinfo=UTC)


def test_datetime_date_only_is_midnight_utc() -> None:
    assert parse_ical_datetime("20250102") == datetime(2025, 1, 2, tzinfo=UTC)


def test_datetime_tzid_converts_to_utc() -> None:
    result = parse_ical_datetime("20250102T090000", "America/New_York")
    assert result == datetime(2025, 1, 2, 14, 0, 0, tzinfo=UTC)
    assert result.utcoffset() == UTC.utcoffset(None)


def test_datetime_tzid_respects_dst() -> None:
    result = parse_ical_datetime("20250702T090000", "America/New_York")
    assert result == datetime(2025, 7, 2, 13, 0, 0, tzinfo=UTC)


def test_datetime_strips_surrounding_whitespace() -> None:
    assert parse_ical_datetime("  20250102T000000Z ") == datetime(2025, 1, 2, tzinfo=UTC)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "2025-01-02T09:00:00Z",
        "20250102T0900",
        "20250102T090000ZZ",
        "not a date",
        "2025010",
    ],
)
def test_datetime_rejects_bad_format(value: str) -> None:
    with pytest.raises(ICalParseError, match="invalid"):
        parse_ical_datetime(value)


@pytest.mark.parametrize(
    "value",
    ["20251301T000000Z", "20250230T000000Z", "20250102T250000Z", "20250102T106000Z"],
)
def test_datetime_rejects_out_of_range_values(value: str) -> None:
    with pytest.raises(ICalParseError, match="out-of-range"):
        parse_ical_datetime(value)


def test_datetime_rejects_out_of_range_date_only() -> None:
    with pytest.raises(ICalParseError, match="out-of-range"):
        parse_ical_datetime("20251301")


def test_datetime_rejects_unknown_tzid() -> None:
    with pytest.raises(ICalParseError, match="unknown TZID"):
        parse_ical_datetime("20250102T090000", "Mars/Olympus_Mons")


def test_datetime_rejects_empty_tzid() -> None:
    with pytest.raises(ICalParseError, match="unknown TZID"):
        parse_ical_datetime("20250102T090000", "")


def test_datetime_rejects_tzid_with_utc_designator() -> None:
    with pytest.raises(ICalParseError, match="TZID must not"):
        parse_ical_datetime("20250102T090000Z", "Europe/Berlin")


def test_datetime_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_ical_datetime(20250102)  # type: ignore[arg-type]


# ---------- parse_vevent_summaries: happy paths ----------


def test_parses_single_event() -> None:
    result = parse_vevent_summaries(_calendar(BASIC_EVENT))
    assert result == [
        VEventSummary(
            uid="abc-123@example.com",
            summary="Team sync",
            dtstart=datetime(2025, 1, 2, 9, 0, tzinfo=UTC),
            dtend=datetime(2025, 1, 2, 10, 0, tzinfo=UTC),
        )
    ]


def test_parses_multiple_events_in_document_order() -> None:
    second = BASIC_EVENT.replace("abc-123", "def-456").replace("Team sync", "Review")
    result = parse_vevent_summaries(_calendar(BASIC_EVENT, second))
    assert [event.uid for event in result] == ["abc-123@example.com", "def-456@example.com"]
    assert [event.summary for event in result] == ["Team sync", "Review"]


def test_empty_input_yields_no_events() -> None:
    assert parse_vevent_summaries("") == []


def test_calendar_without_events_yields_empty_list() -> None:
    assert parse_vevent_summaries("BEGIN:VCALENDAR\r\nEND:VCALENDAR\r\n") == []


def test_missing_dtend_and_summary_default_to_none() -> None:
    text = "BEGIN:VEVENT\nUID:u1\nDTSTART:20250102\nEND:VEVENT\n"
    (event,) = parse_vevent_summaries(text)
    assert event.summary is None
    assert event.dtend is None
    assert event.dtstart == datetime(2025, 1, 2, tzinfo=UTC)


def test_folded_summary_is_unfolded() -> None:
    text = (
        "BEGIN:VEVENT\r\nUID:u2\r\nSUMMARY:Quarterly planning and\r\n  budget review\r\n"
        "DTSTART:20250102T090000Z\r\nEND:VEVENT\r\n"
    )
    (event,) = parse_vevent_summaries(text)
    assert event.summary == "Quarterly planning and budget review"


def test_summary_text_escapes_are_decoded() -> None:
    text = (
        "BEGIN:VEVENT\nUID:u3\nSUMMARY:Lunch\\, dinner\\; tea\\nand\\\\cake\\Q\n"
        "DTSTART:20250102T090000Z\nEND:VEVENT\n"
    )
    (event,) = parse_vevent_summaries(text)
    assert event.summary == "Lunch, dinner; tea\nand\\cake\\Q"


def test_property_names_are_case_insensitive() -> None:
    text = "begin:vevent\nuid:lower\nsummary:ok\ndtstart:20250102T090000Z\nend:vevent\n"
    (event,) = parse_vevent_summaries(text)
    assert event.uid == "lower"
    assert event.summary == "ok"


def test_tzid_parameter_is_applied_to_dtstart_and_dtend() -> None:
    text = (
        "BEGIN:VEVENT\nUID:tz\n"
        'DTSTART;TZID="America/New_York":20250102T090000\n'
        "DTEND;TZID=Europe/Berlin:20250102T200000\n"
        "END:VEVENT\n"
    )
    (event,) = parse_vevent_summaries(text)
    assert event.dtstart == datetime(2025, 1, 2, 14, 0, tzinfo=UTC)
    assert event.dtend == datetime(2025, 1, 2, 19, 0, tzinfo=UTC)


def test_date_valued_dtstart_and_dtend() -> None:
    text = "BEGIN:VEVENT\nUID:allday\nDTSTART;VALUE=DATE:20250102\nDTEND;VALUE=DATE:20250103\nEND:VEVENT\n"
    (event,) = parse_vevent_summaries(text)
    assert event.dtstart == datetime(2025, 1, 2, tzinfo=UTC)
    assert event.dtend == datetime(2025, 1, 3, tzinfo=UTC)


def test_equal_dtstart_and_dtend_is_allowed() -> None:
    text = "BEGIN:VEVENT\nUID:zero\nDTSTART:20250102T090000Z\nDTEND:20250102T090000Z\nEND:VEVENT\n"
    (event,) = parse_vevent_summaries(text)
    assert event.dtend == event.dtstart


def test_uid_value_colons_are_preserved() -> None:
    text = "BEGIN:VEVENT\nUID:a:b:c\nDTSTART:20250102T090000Z\nEND:VEVENT\n"
    (event,) = parse_vevent_summaries(text)
    assert event.uid == "a:b:c"


def test_nested_valarm_properties_are_ignored() -> None:
    text = (
        "BEGIN:VEVENT\nUID:outer\nSUMMARY:Real\nDTSTART:20250102T090000Z\n"
        "BEGIN:VALARM\nSUMMARY:Alarm text\nDTSTART:20991231T000000Z\nACTION:EMAIL\nEND:VALARM\n"
        "DTEND:20250102T100000Z\nEND:VEVENT\n"
    )
    (event,) = parse_vevent_summaries(text)
    assert event.summary == "Real"
    assert event.dtstart == datetime(2025, 1, 2, 9, tzinfo=UTC)
    assert event.dtend == datetime(2025, 1, 2, 10, tzinfo=UTC)


def test_result_is_deterministic() -> None:
    text = _calendar(BASIC_EVENT)
    assert parse_vevent_summaries(text) == parse_vevent_summaries(text)


def test_summary_dataclass_is_frozen() -> None:
    (event,) = parse_vevent_summaries(_calendar(BASIC_EVENT))
    with pytest.raises(AttributeError):
        event.uid = "other"  # type: ignore[misc]


# ---------- parse_vevent_summaries: error paths ----------


@pytest.mark.parametrize(
    "text",
    [
        "BEGIN:VEVENT\nSUMMARY:x\nDTSTART:20250102T090000Z\nEND:VEVENT\n",
        "BEGIN:VEVENT\nUID:\nDTSTART:20250102T090000Z\nEND:VEVENT\n",
    ],
)
def test_missing_or_empty_uid_is_rejected(text: str) -> None:
    with pytest.raises(ICalParseError, match="UID"):
        parse_vevent_summaries(text)


def test_missing_dtstart_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="DTSTART"):
        parse_vevent_summaries("BEGIN:VEVENT\nUID:x\nEND:VEVENT\n")


def test_invalid_dtstart_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="invalid"):
        parse_vevent_summaries("BEGIN:VEVENT\nUID:x\nDTSTART:garbage\nEND:VEVENT\n")


def test_invalid_dtend_is_rejected() -> None:
    text = "BEGIN:VEVENT\nUID:x\nDTSTART:20250102T090000Z\nDTEND:20251399T000000Z\nEND:VEVENT\n"
    with pytest.raises(ICalParseError, match="out-of-range"):
        parse_vevent_summaries(text)


def test_dtend_before_dtstart_is_rejected() -> None:
    text = "BEGIN:VEVENT\nUID:x\nDTSTART:20250102T100000Z\nDTEND:20250102T090000Z\nEND:VEVENT\n"
    with pytest.raises(ICalParseError, match="earlier"):
        parse_vevent_summaries(text)


@pytest.mark.parametrize("prop", ["UID:a", "SUMMARY:b", "DTSTART:20250102T090000Z", "DTEND:20250102T100000Z"])
def test_duplicate_tracked_property_is_rejected(prop: str) -> None:
    text = (
        "BEGIN:VEVENT\nUID:x\nDTSTART:20250102T090000Z\n"
        f"{prop}\n{prop}\nEND:VEVENT\n"
    )
    with pytest.raises(ICalParseError, match="duplicate"):
        parse_vevent_summaries(text)


def test_unterminated_vevent_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="missing END:VEVENT"):
        parse_vevent_summaries("BEGIN:VEVENT\nUID:x\nDTSTART:20250102T090000Z\n")


def test_stray_end_vevent_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="without matching"):
        parse_vevent_summaries("END:VEVENT\n")


def test_nested_vevent_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="nested"):
        parse_vevent_summaries("BEGIN:VEVENT\nUID:x\nBEGIN:VEVENT\n")


def test_mismatched_end_inside_vevent_is_rejected() -> None:
    text = "BEGIN:VEVENT\nUID:x\nDTSTART:20250102T090000Z\nEND:VCALENDAR\n"
    with pytest.raises(ICalParseError, match="inside an open VEVENT"):
        parse_vevent_summaries(text)


def test_line_without_colon_is_rejected_without_echoing_content() -> None:
    with pytest.raises(ICalParseError, match="missing ':'") as info:
        parse_vevent_summaries("BEGIN:VEVENT\nSECRET-TOKEN-VALUE\n")
    assert "SECRET-TOKEN-VALUE" not in str(info.value)


def test_line_without_property_name_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="property name"):
        parse_vevent_summaries("BEGIN:VEVENT\n:value\n")


def test_orphan_continuation_is_rejected() -> None:
    with pytest.raises(ICalParseError, match="continuation"):
        parse_vevent_summaries(" BEGIN:VEVENT\n")


@pytest.mark.parametrize("bad", [None, b"BEGIN:VEVENT", 42])
def test_non_string_input_is_rejected(bad: object) -> None:
    with pytest.raises(TypeError):
        parse_vevent_summaries(bad)  # type: ignore[arg-type]


def test_invalid_error_is_a_value_error() -> None:
    assert issubclass(ICalParseError, ValueError)
