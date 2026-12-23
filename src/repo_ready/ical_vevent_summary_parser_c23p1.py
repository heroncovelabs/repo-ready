"""Parse iCalendar VEVENT blocks into deterministic UTC summaries.

This is a small RFC 5545 subset.  Content lines are unfolded (a CRLF or LF
followed by a space or tab continues the previous line), then every
``BEGIN:VEVENT`` / ``END:VEVENT`` block is reduced to a :class:`VEvent` holding
the UID, SUMMARY, DTSTART and DTEND values.

Times are returned as timezone-aware UTC datetimes:

* ``...T...Z`` is taken as UTC.
* ``TZID=...`` is converted from the named zone (IANA names via :mod:`zoneinfo`).
* Floating times (no ``Z`` and no ``TZID``) and all-day ``VALUE=DATE`` values
  are interpreted as UTC; all-day values become midnight UTC.

Nested components inside a VEVENT (for example ``VALARM``) are skipped so their
properties never leak into the event.  Malformed input raises
:class:`ValueError` with a message describing the problem.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = ["VEvent", "parse_vevents", "unfold_lines"]

_VEVENT = "VEVENT"
_KEPT_PROPERTIES = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})
_DATE_TIME_RE = re.compile(
    r"\A(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z?)\Z"
)
_DATE_RE = re.compile(r"\A(\d{4})(\d{2})(\d{2})\Z")
_ALLOWED_VALUE_TYPES = frozenset({"", "DATE", "DATE-TIME"})


@dataclass(frozen=True)
class VEvent:
    """Summary of one VEVENT block with UTC timestamps.

    ``summary`` is ``None`` when the event has no SUMMARY property and
    ``dtend`` is ``None`` when it has no DTEND property.
    """

    uid: str
    summary: str | None
    dtstart: datetime
    dtend: datetime | None


def unfold_lines(text: str) -> list[str]:
    """Return the logical content lines of ``text`` with folding removed.

    Blank lines are dropped.  A continuation line with no preceding content
    line raises :class:`ValueError`.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines: list[str] = []
    for raw in re.split(r"\r?\n", text):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise ValueError("continuation line without a preceding content line")
            lines[-1] += raw[1:]
        elif raw != "":
            lines.append(raw)
    return lines


def parse_vevents(text: str) -> list[VEvent]:
    """Parse every VEVENT block in ``text`` and return them in document order.

    Raises :class:`ValueError` for unterminated or nested VEVENT blocks, an
    END line that does not match, duplicated UID/SUMMARY/DTSTART/DTEND
    properties, a missing UID or DTSTART, an unparseable time value, or a
    DTEND earlier than DTSTART.
    """
    events: list[VEvent] = []
    current: dict[str, tuple[dict[str, str], str]] | None = None
    depth = 0
    for line in unfold_lines(text):
        name, params, value = _split_property(line)
        if current is None:
            if name == "BEGIN" and value.upper() == _VEVENT:
                current = {}
                depth = 0
            elif name == "END" and value.upper() == _VEVENT:
                raise ValueError("END:VEVENT without matching BEGIN:VEVENT")
            continue
        if name == "BEGIN":
            if value.upper() == _VEVENT and depth == 0:
                raise ValueError("nested VEVENT inside VEVENT")
            depth += 1
            continue
        if name == "END":
            if depth:
                depth -= 1
                continue
            if value.upper() != _VEVENT:
                raise ValueError(f"END:{value} does not match BEGIN:VEVENT")
            events.append(_build_event(current))
            current = None
            continue
        if depth or name not in _KEPT_PROPERTIES:
            continue
        if name in current:
            raise ValueError(f"duplicate {name} property in VEVENT")
        current[name] = (params, value)
    if current is not None:
        raise ValueError("unterminated VEVENT: missing END:VEVENT")
    return events


def _split_unquoted(text: str, separator: str) -> list[str]:
    """Split ``text`` on ``separator`` characters that are outside double quotes."""
    parts: list[str] = []
    start = 0
    in_quotes = False
    for index, char in enumerate(text):
        if char == '"':
            in_quotes = not in_quotes
        elif char == separator and not in_quotes:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _split_property(line: str) -> tuple[str, dict[str, str], str]:
    """Split a content line into upper-case name, parameters and raw value."""
    in_quotes = False
    colon = -1
    for index, char in enumerate(line):
        if char == '"':
            in_quotes = not in_quotes
        elif char == ":" and not in_quotes:
            colon = index
            break
    if colon < 0:
        raise ValueError(f"content line has no ':' separator: {line!r}")
    head, value = line[:colon], line[colon + 1 :]
    pieces = _split_unquoted(head, ";")
    name = pieces[0].strip().upper()
    if not name:
        raise ValueError(f"content line has an empty property name: {line!r}")
    params: dict[str, str] = {}
    for piece in pieces[1:]:
        key, sep, param_value = piece.partition("=")
        if not sep or not key:
            raise ValueError(f"malformed parameter {piece!r} in {name}")
        params[key.strip().upper()] = param_value.strip().strip('"')
    return name, params, value


def _unescape_text(value: str) -> str:
    """Undo iCalendar TEXT escaping (``\\n``, ``\\,``, ``\\;``, ``\\\\``)."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            following = value[index + 1]
            out.append("\n" if following in "nN" else following)
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _load_zone(tzid: str) -> ZoneInfo:
    try:
        return ZoneInfo(tzid)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown TZID {tzid!r}") from exc


def _parse_time(name: str, params: dict[str, str], value: str) -> datetime:
    """Convert a DTSTART/DTEND value into an aware UTC datetime."""
    value_type = params.get("VALUE", "").upper()
    if value_type not in _ALLOWED_VALUE_TYPES:
        raise ValueError(f"unsupported VALUE={value_type} for {name}")
    tzid = params.get("TZID")

    match = _DATE_TIME_RE.match(value)
    if match:
        year, month, day, hour, minute, second, zulu = match.groups()
        try:
            naive = datetime(
                int(year), int(month), int(day),
                int(hour), int(minute), int(second),
            )
        except ValueError as exc:
            raise ValueError(f"invalid {name} value {value!r}") from exc
        if zulu:
            if tzid:
                raise ValueError(f"{name} must not combine 'Z' with TZID")
            return naive.replace(tzinfo=timezone.utc)
    else:
        match = _DATE_RE.match(value)
        if not match:
            raise ValueError(f"invalid {name} value {value!r}")
        year, month, day = match.groups()
        try:
            naive = datetime(int(year), int(month), int(day))
        except ValueError as exc:
            raise ValueError(f"invalid {name} value {value!r}") from exc

    if tzid:
        return naive.replace(tzinfo=_load_zone(tzid)).astimezone(timezone.utc)
    return naive.replace(tzinfo=timezone.utc)


def _build_event(props: dict[str, tuple[dict[str, str], str]]) -> VEvent:
    if "UID" not in props:
        raise ValueError("VEVENT is missing UID")
    if "DTSTART" not in props:
        raise ValueError("VEVENT is missing DTSTART")

    uid = _unescape_text(props["UID"][1]).strip()
    if not uid:
        raise ValueError("VEVENT UID must not be empty")
    summary = _unescape_text(props["SUMMARY"][1]) if "SUMMARY" in props else None
    dtstart = _parse_time("DTSTART", *props["DTSTART"])
    dtend = _parse_time("DTEND", *props["DTEND"]) if "DTEND" in props else None
    if dtend is not None and dtend < dtstart:
        raise ValueError(f"DTEND is before DTSTART for UID {uid!r}")
    return VEvent(uid=uid, summary=summary, dtstart=dtstart, dtend=dtend)
