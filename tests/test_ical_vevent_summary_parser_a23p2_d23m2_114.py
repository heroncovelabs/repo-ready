"""Tests for the iCalendar VEVENT summary parser."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from repo_ready.ical_vevent_summary_parser_a23p2_d23m2_114 import (
    VEventSummary,
    parse_vevents,
    unfold_lines,
)

START = "DTSTART:20260102T030405Z"
START_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _event(*lines: str) -> str:
    return "\r\n".join(("BEGIN:VEVENT", *lines, "END:VEVENT", ""))


def _minimal(*extra: str) -> str:
    return _event("UID:a", START, *extra)


def test_parses_calendar_in_document_order() -> None:
    text = (
        "BEGIN:VCALENDAR\r\nVERSION:2.0\r\n"
        + _event("UID:b", "SUMMARY:Second id", START, "DTEND:20260102T040000Z")
        + _event("UID:a", START)
        + "END:VCALENDAR\r\n"
    )
    assert parse_vevents(text) == (
        VEventSummary(
            "b",
            "Second id",
            START_AT,
            datetime(2026, 1, 2, 4, 0, 0, tzinfo=timezone.utc),
        ),
        VEventSummary("a", None, START_AT, None),
    )


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"])
def test_unfolds_space_and_tab_continuations(newline: str) -> None:
    text = newline.join(
        (
            "BEGIN:VEVENT",
            "UID:abc",
            " def",
            "SUMMARY:Team",
            "  meet",
            "\ting",
            "DTST",
            " ART:20260102T0304",
            " 05Z",
            "END:VEVENT",
        )
    )
    assert parse_vevents(text) == (
        VEventSummary("abcdef", "Team meeting", START_AT, None),
    )


def test_unfold_lines_reports_starting_line_numbers() -> None:
    assert unfold_lines("A:1\r\n 2\r\nB:3") == ((1, "A:12"), (3, "B:3"))


def test_byte_order_mark_and_case_insensitive_names() -> None:
    text = "\ufeffbegin:vevent\nuid:a\ndtstart:20260102T030405Z\nend:VEvent\n"
    assert parse_vevents(text) == (VEventSummary("a", None, START_AT, None),)


def test_text_escapes_are_decoded() -> None:
    (event,) = parse_vevents(_minimal(r"SUMMARY:a\, b\; c\\n\nd\Ne\q"))
    assert event.summary == "a, b; c\\n\nd\ne\\q"


def test_empty_summary_and_unicode_separator_are_preserved() -> None:
    assert parse_vevents(_minimal("SUMMARY:"))[0].summary == ""
    assert parse_vevents(_minimal("SUMMARY:x\u2028y"))[0].summary == "x\u2028y"


def test_parameters_including_quoted_colons_are_accepted() -> None:
    text = _event(
        "UID:a",
        'SUMMARY;ALTREP="http://example.com/a;b":Title: part',
        "DTSTART;VALUE=DATE-TIME:20260102T030405Z",
    )
    assert parse_vevents(text) == (
        VEventSummary("a", "Title: part", START_AT, None),
    )


def test_nested_components_and_outside_content_are_ignored() -> None:
    text = (
        "not a content line\nSUMMARY:outside\n"
        + _minimal(
            "BEGIN:VALARM", "SUMMARY:alarm", "UID:alarm", "END:VALARM", "X-A:1"
        )
    )
    assert parse_vevents(text) == (VEventSummary("a", None, START_AT, None),)


@pytest.mark.parametrize("text", ["", "\r\n\r\n", "BEGIN:VCALENDAR\nEND:VCALENDAR"])
def test_text_without_events_yields_empty_tuple(text: str) -> None:
    assert parse_vevents(text) == ()


@pytest.mark.parametrize("value", [None, b"BEGIN:VEVENT", 3])
def test_non_string_input_is_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        parse_vevents(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "line",
    [
        "DTEND:20260102T030405",
        "DTEND:20260102",
        "DTEND;VALUE=DATE:20260102",
        "DTEND;TZID=Europe/Paris:20260102T030405Z",
        "DTEND:20260102T030405+0000",
        "DTEND:",
    ],
)
def test_non_utc_timestamps_are_rejected(line: str) -> None:
    with pytest.raises(ValueError, match="line 4: DTEND must be a UTC date-time"):
        parse_vevents(_minimal(line))


@pytest.mark.parametrize("value", ["20260230T000000Z", "20260101T240000Z"])
def test_out_of_range_timestamps_are_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="line 3: DTSTART is out of range"):
        parse_vevents(_event("UID:a", f"DTSTART:{value}"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_event(START), "line 1: VEVENT is missing UID"),
        (_event("UID:a"), "line 1: VEVENT is missing DTSTART"),
        (_event("UID:", START), "line 2: UID must not be empty"),
        (_minimal("UID:b"), "line 4: duplicate UID property"),
        (_minimal(START), "line 4: duplicate DTSTART property"),
        (_minimal("garbage"), "line 4: malformed content line"),
        (_minimal("BEGIN:VEVENT"), "line 4: VEVENT blocks must not be nested"),
        (_minimal("END:VALARM"), "line 4: mismatched END line"),
        (_minimal("BEGIN:VALARM"), "line 5: mismatched END line"),
        ("END:VEVENT", "line 1: END:VEVENT without BEGIN:VEVENT"),
        ("BEGIN:VEVENT\nUID:a", "line 1: VEVENT is not terminated"),
        (" UID:a", "line 1: continuation line has no preceding line"),
    ],
)
def test_invalid_documents_are_rejected(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_vevents(text)
