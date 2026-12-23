"""Parse iCalendar ``VEVENT`` blocks into deterministic UTC summaries.

Content lines are unfolded per RFC 5545 (a line beginning with a space or tab
continues the previous line).  Each ``VEVENT`` yields a :class:`VEventSummary`
with the UID, SUMMARY, DTSTART and DTEND values.  Date-times are normalised to
timezone-aware UTC datetimes:

* ``...Z`` values are UTC.
* ``TZID`` parameters are converted to UTC using :mod:`zoneinfo`.
* Floating values (no ``Z`` and no ``TZID``) and ``VALUE=DATE`` values are
  interpreted as UTC (dates at midnight).

Malformed input raises :class:`ICalParseError` (a :class:`ValueError`).
Non-string input raises :class:`TypeError`.  Components other than ``VEVENT``
(for example ``VCALENDAR`` or ``VALARM``) are not summarised, and their
properties are never mistaken for event properties.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

__all__ = [
    "ICalParseError",
    "VEventSummary",
    "parse_ical_datetime",
    "parse_vevent_summaries",
    "unfold_lines",
]

_TRACKED_PROPERTIES = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})
_DATETIME_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z?)$")
_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_LINE_BREAK_RE = re.compile(r"\r?\n")
_ESCAPES = {"\\": "\\", ",": ",", ";": ";", "n": "\n", "N": "\n"}


class ICalParseError(ValueError):
    """Raised when iCalendar content is malformed or semantically invalid."""


@dataclass(frozen=True)
class VEventSummary:
    """The identifying fields of one ``VEVENT`` component."""

    uid: str
    summary: str | None
    dtstart: datetime
    dtend: datetime | None


def unfold_lines(text: str) -> list[str]:
    """Split ``text`` into logical content lines, undoing RFC 5545 folding.

    Empty lines are dropped.  A folded continuation with no preceding content
    line raises :class:`ICalParseError`.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines: list[str] = []
    for raw in _LINE_BREAK_RE.split(text):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise ICalParseError("continuation line without a preceding content line")
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return [line for line in lines if line != ""]


def parse_ical_datetime(value: str, tzid: str | None = None) -> datetime:
    """Convert an iCalendar date or date-time string to an aware UTC datetime.

    ``value`` may be ``YYYYMMDD`` (midnight UTC), ``YYYYMMDDTHHMMSSZ`` (UTC),
    or ``YYYYMMDDTHHMMSS`` (floating, treated as UTC unless ``tzid`` is given).
    ``tzid`` is an IANA zone name; it cannot be combined with the ``Z`` suffix.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a str")
    text = value.strip()

    date_match = _DATE_RE.match(text)
    if date_match:
        year, month, day = (int(group) for group in date_match.groups())
        return _build(year, month, day, 0, 0, 0, timezone.utc, value)

    match = _DATETIME_RE.match(text)
    if not match:
        raise ICalParseError(f"invalid iCalendar date-time: {value!r}")
    year, month, day, hour, minute, second = (int(group) for group in match.groups()[:6])
    is_utc = match.group(7) == "Z"

    if is_utc:
        if tzid is not None:
            raise ICalParseError("TZID must not be combined with a UTC 'Z' designator")
        return _build(year, month, day, hour, minute, second, timezone.utc, value)

    if tzid is None:
        return _build(year, month, day, hour, minute, second, timezone.utc, value)

    try:
        zone = ZoneInfo(tzid)
    except (ValueError, KeyError) as exc:
        raise ICalParseError(f"unknown TZID: {tzid!r}") from exc
    local = _build(year, month, day, hour, minute, second, zone, value)
    return local.astimezone(timezone.utc)


def parse_vevent_summaries(text: str) -> list[VEventSummary]:
    """Return one :class:`VEventSummary` per ``VEVENT`` found in ``text``.

    Summaries are returned in document order.  ``UID`` and ``DTSTART`` are
    required; ``SUMMARY`` and ``DTEND`` default to ``None`` when absent.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    summaries: list[VEventSummary] = []
    props: dict[str, tuple[Mapping[str, str], str]] | None = None
    nested = 0
    for line in unfold_lines(text):
        name, params, value = _parse_property(line)
        if name == "BEGIN":
            if props is None:
                if value.upper() == "VEVENT":
                    props = {}
            elif value.upper() == "VEVENT":
                raise ICalParseError("nested BEGIN:VEVENT inside an open VEVENT")
            else:
                nested += 1
        elif name == "END":
            if props is None:
                if value.upper() == "VEVENT":
                    raise ICalParseError("END:VEVENT without matching BEGIN:VEVENT")
            elif nested:
                nested -= 1
            elif value.upper() == "VEVENT":
                summaries.append(_build_summary(props))
                props = None
            else:
                raise ICalParseError(f"END:{value.upper()} inside an open VEVENT")
        elif props is not None and nested == 0 and name in _TRACKED_PROPERTIES:
            if name in props:
                raise ICalParseError(f"duplicate {name} property in VEVENT")
            props[name] = (params, value)

    if props is not None:
        raise ICalParseError("VEVENT is missing END:VEVENT")
    return summaries


def _parse_property(line: str) -> tuple[str, dict[str, str], str]:
    """Split a content line into upper-case name, parameters and raw value."""
    head, sep, value = line.partition(":")
    if not sep:
        raise ICalParseError("malformed content line: missing ':'")
    parts = head.split(";")
    name = parts[0].strip().upper()
    if not name:
        raise ICalParseError("malformed content line: missing property name")
    params: dict[str, str] = {}
    for part in parts[1:]:
        key, _, param_value = part.partition("=")
        params[key.strip().upper()] = param_value.strip().strip('"')
    return name, params, value


def _build_summary(props: Mapping[str, tuple[Mapping[str, str], str]]) -> VEventSummary:
    if "UID" not in props:
        raise ICalParseError("VEVENT is missing UID")
    if "DTSTART" not in props:
        raise ICalParseError("VEVENT is missing DTSTART")

    uid = _unescape(props["UID"][1])
    if not uid:
        raise ICalParseError("VEVENT UID must not be empty")
    summary = _unescape(props["SUMMARY"][1]) if "SUMMARY" in props else None

    dtstart = _datetime_property(props["DTSTART"])
    dtend = _datetime_property(props["DTEND"]) if "DTEND" in props else None
    if dtend is not None and dtend < dtstart:
        raise ICalParseError("DTEND is earlier than DTSTART")
    return VEventSummary(uid=uid, summary=summary, dtstart=dtstart, dtend=dtend)


def _datetime_property(prop: tuple[Mapping[str, str], str]) -> datetime:
    params, value = prop
    return parse_ical_datetime(value, params.get("TZID"))


def _unescape(value: str) -> str:
    """Undo RFC 5545 TEXT escaping; unknown escapes keep their backslash."""
    out: list[str] = []
    i = 0
    while i < len(value):
        if value[i] == "\\" and i + 1 < len(value) and value[i + 1] in _ESCAPES:
            out.append(_ESCAPES[value[i + 1]])
            i += 2
        else:
            out.append(value[i])
            i += 1
    return "".join(out)


def _build(
    year: int,
    month: int,
    day: int,
    hour: int,
    minute: int,
    second: int,
    tz: timezone | ZoneInfo,
    original: str,
) -> datetime:
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=tz)
    except ValueError as exc:
        raise ICalParseError(f"out-of-range iCalendar date-time: {original!r}") from exc
