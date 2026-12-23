"""Extract event summaries from iCalendar (RFC 5545) ``VEVENT`` blocks.

:func:`parse_vevents` unfolds content lines and returns one
:class:`VEventSummary` per ``VEVENT``, in document order, holding its ``UID``,
``SUMMARY``, ``DTSTART`` and ``DTEND``.

Only the UTC date-time form (``YYYYMMDDTHHMMSSZ``) is accepted for
``DTSTART`` and ``DTEND``; floating times, ``TZID`` times and all-day dates
are rejected rather than guessed at.  Properties of components nested in an
event (such as ``VALARM``) and of components other than ``VEVENT`` are
ignored.  Error messages name a line number but never include document content.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_EXTRACTED = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_PARAM_VALUE = r'(?:"[^"]*"|[^";:,]*)'
_PARAM = rf";[A-Za-z0-9-]+={_PARAM_VALUE}(?:,{_PARAM_VALUE})*"
_CONTENT_LINE_RE = re.compile(
    rf"(?P<name>[A-Za-z0-9-]+)(?P<params>(?:{_PARAM})*):(?P<value>.*)"
)
_PARAM_RE = re.compile(
    rf";(?P<key>[A-Za-z0-9-]+)=(?P<value>{_PARAM_VALUE}(?:,{_PARAM_VALUE})*)"
)
_UTC_RE = re.compile(r"([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{2})([0-9]{2})([0-9]{2})Z")
_ESCAPE_RE = re.compile(r"\\([\\;,nN])")


@dataclass(frozen=True)
class VEventSummary:
    """The extracted properties of one ``VEVENT``.

    ``dtstart`` and ``dtend`` are timezone-aware UTC datetimes.  ``summary``
    and ``dtend`` are ``None`` when the event does not carry the property.
    """

    uid: str
    summary: str | None
    dtstart: datetime
    dtend: datetime | None


def _unfold(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(line_number, logical_line)`` pairs with folding removed.

    A physical line starting with a space or tab continues the previous one;
    exactly that one whitespace character is dropped.  The line number is that
    of the first physical line.  Empty logical lines are skipped.
    """
    start = 0
    parts: list[str] = []
    for number, line in enumerate(_LINE_BREAK_RE.split(text), start=1):
        if line.startswith((" ", "\t")):
            if not parts:
                raise ValueError(f"line {number}: continuation with no previous line")
            parts.append(line[1:])
            continue
        logical = "".join(parts)
        if logical:
            yield start, logical
        start, parts = number, [line]
    logical = "".join(parts)
    if logical:
        yield start, logical


def _unescape(value: str) -> str:
    """Decode RFC 5545 TEXT escapes; unknown escapes are left unchanged."""
    return _ESCAPE_RE.sub(
        lambda match: "\n" if match.group(1) in "nN" else match.group(1), value
    )


def _parse_utc(name: str, params: str, value: str, number: int) -> datetime:
    """Parse a ``DTSTART``/``DTEND`` value in UTC date-time form."""
    error = f"line {number}: {name} is not a valid UTC date-time"
    for param in _PARAM_RE.finditer(params):
        key = param.group("key").upper()
        if key == "TZID" or (
            key == "VALUE" and param.group("value").upper() != "DATE-TIME"
        ):
            raise ValueError(error)
    match = _UTC_RE.fullmatch(value)
    if match is None:
        raise ValueError(error)
    year, month, day, hour, minute, second = (int(part) for part in match.groups())
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        raise ValueError(error) from None


def _build_event(
    properties: dict[str, tuple[int, str, str]], number: int
) -> VEventSummary:
    """Build a :class:`VEventSummary` from the properties of one event."""
    for required in ("UID", "DTSTART"):
        if required not in properties:
            raise ValueError(f"line {number}: VEVENT is missing {required}")

    uid = _unescape(properties["UID"][2])
    if not uid:
        raise ValueError(f"line {properties['UID'][0]}: UID is empty")

    times: dict[str, datetime] = {}
    for name in ("DTSTART", "DTEND"):
        if name in properties:
            line_number, params, value = properties[name]
            times[name] = _parse_utc(name, params, value, line_number)

    summary = properties.get("SUMMARY")
    return VEventSummary(
        uid=uid,
        summary=None if summary is None else _unescape(summary[2]),
        dtstart=times["DTSTART"],
        dtend=times.get("DTEND"),
    )


def parse_vevents(ical_text: str) -> tuple[VEventSummary, ...]:
    """Parse every ``VEVENT`` in ``ical_text``, in document order.

    Lines may end in CRLF, LF or CR.  Property and component names are
    case-insensitive.  ``UID`` and ``DTSTART`` are required in every event;
    ``SUMMARY`` and ``DTEND`` are optional.  Text without any ``VEVENT``,
    including empty input, yields an empty tuple.

    Raises:
        TypeError: if ``ical_text`` is not a string.
        ValueError: if components are unbalanced or a ``VEVENT`` is nested in
            another, a line in an event is malformed, an extracted property is
            repeated, a required property is missing, ``UID`` is empty, or a
            timestamp is not a valid UTC date-time.
    """
    if not isinstance(ical_text, str):
        raise TypeError("ical_text must be a str")

    events: list[VEventSummary] = []
    stack: list[str] = []
    properties: dict[str, tuple[int, str, str]] = {}
    event_line = 0

    for number, line in _unfold(ical_text.removeprefix(_BOM)):
        match = _CONTENT_LINE_RE.fullmatch(line)
        if match is None:
            if "VEVENT" in stack:
                raise ValueError(f"line {number}: malformed content line")
            continue
        name = match.group("name").upper()

        if name == "BEGIN":
            component = match.group("value").strip().upper()
            if component == "VEVENT":
                if "VEVENT" in stack:
                    raise ValueError(f"line {number}: nested VEVENT")
                properties, event_line = {}, number
            stack.append(component)
        elif name == "END":
            component = match.group("value").strip().upper()
            if not stack or stack[-1] != component:
                raise ValueError(f"line {number}: END does not match an open BEGIN")
            stack.pop()
            if component == "VEVENT":
                events.append(_build_event(properties, event_line))
        elif name in _EXTRACTED and stack and stack[-1] == "VEVENT":
            if name in properties:
                raise ValueError(f"line {number}: duplicate {name}")
            properties[name] = (number, match.group("params"), match.group("value"))

    if stack:
        raise ValueError("unterminated component at end of input")
    return tuple(events)
