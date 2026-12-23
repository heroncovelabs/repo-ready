"""Extract UID, SUMMARY, DTSTART and DTEND from iCalendar VEVENT blocks.

The parser follows the parts of RFC 5545 needed for a compact event summary:

* Folded content lines (a line break followed by a single space or tab) are
  unfolded before parsing.  Both CRLF and bare LF line endings are accepted.
* Property names and component names are case-insensitive.
* Parameter values may be double-quoted and may then contain ``:`` or ``;``.
* SUMMARY text escapes (``\\n``, ``\\N``, ``\\,``, ``\\;``, ``\\\\``) are decoded.
* DTSTART and DTEND must be UTC date-times (``YYYYMMDDTHHMMSSZ``); floating
  times, ``TZID`` references and ``VALUE=DATE`` values are rejected because
  they cannot be converted to UTC without extra context.

Properties of sub-components nested inside a VEVENT (such as VALARM) are
ignored.  Events are returned in document order.  Every malformed input raises
:class:`ICalParseError` with the 1-based (unfolded) line number when known.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

_UTC_DATETIME_RE = re.compile(r"^(\d{8})T(\d{6})Z$")
_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_TEXT_ESCAPES = {"n": "\n", "N": "\n", ",": ",", ";": ";", "\\": "\\"}
_TRACKED = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})


class ICalParseError(ValueError):
    """Raised when iCalendar input is malformed or unsupported."""


@dataclass(frozen=True)
class VEventSummary:
    """The summary fields of one VEVENT.

    ``dtstart`` and ``dtend`` are timezone-aware UTC datetimes.  ``summary``
    and ``dtend`` are ``None`` when the event does not define them.
    """

    uid: str
    summary: str | None
    dtstart: datetime
    dtend: datetime | None


@dataclass(frozen=True)
class ContentLine:
    """One unfolded content line split into name, parameters and value."""

    name: str
    params: dict[str, str]
    value: str


def unfold_lines(text: str) -> list[str]:
    """Return the logical content lines of ``text`` with folding removed."""
    if not isinstance(text, str):
        raise ICalParseError(f"expected str input, got {type(text).__name__}")
    lines: list[str] = []
    for physical in text.replace("\r\n", "\n").split("\n"):
        if physical[:1] in (" ", "\t"):
            if not lines:
                raise ICalParseError("line 1: continuation line without a preceding line")
            lines[-1] += physical[1:]
        else:
            lines.append(physical)
    return lines


def parse_content_line(line: str, line_number: int = 0) -> ContentLine:
    """Split ``line`` into an upper-cased name, parameters and raw value."""
    where = f"line {line_number}: " if line_number else ""
    in_quotes = False
    colon = -1
    for index, char in enumerate(line):
        if char == '"':
            in_quotes = not in_quotes
        elif char == ":" and not in_quotes:
            colon = index
            break
    if colon == -1:
        raise ICalParseError(f"{where}missing ':' in content line")

    name, *raw_params = _split_unquoted(line[:colon], ";")
    if not _NAME_RE.match(name):
        raise ICalParseError(f"{where}invalid property name {name!r}")

    params: dict[str, str] = {}
    for raw in raw_params:
        key, sep, value = raw.partition("=")
        if not sep or not _NAME_RE.match(key):
            raise ICalParseError(f"{where}invalid parameter {raw!r}")
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        params[key.upper()] = value
    return ContentLine(name=name.upper(), params=params, value=line[colon + 1 :])


def parse_utc_datetime(value: str, params: dict[str, str] | None = None) -> datetime:
    """Parse a ``YYYYMMDDTHHMMSSZ`` value into an aware UTC datetime."""
    params = params or {}
    if "TZID" in params:
        raise ICalParseError(f"TZID date-times are not supported: {value!r}")
    if params.get("VALUE", "DATE-TIME").upper() != "DATE-TIME":
        raise ICalParseError(f"expected a DATE-TIME value, got VALUE={params['VALUE']}")
    match = _UTC_DATETIME_RE.match(value)
    if match is None:
        raise ICalParseError(f"expected a UTC date-time like 20240101T120000Z, got {value!r}")
    try:
        parsed = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")
    except ValueError as exc:
        raise ICalParseError(f"invalid date-time {value!r}") from exc
    return parsed.replace(tzinfo=timezone.utc)


def unescape_text(value: str) -> str:
    """Decode RFC 5545 TEXT escapes in ``value``."""
    out: list[str] = []
    chars = iter(value)
    for char in chars:
        if char != "\\":
            out.append(char)
            continue
        escaped = next(chars, "")
        if escaped not in _TEXT_ESCAPES:
            raise ICalParseError(f"invalid text escape '\\{escaped}' in {value!r}")
        out.append(_TEXT_ESCAPES[escaped])
    return "".join(out)


def parse_vevents(text: str) -> list[VEventSummary]:
    """Parse every VEVENT in ``text`` and return their summaries in order."""
    events: list[VEventSummary] = []
    stack: list[str] = []
    fields: dict[str, ContentLine] = {}
    event_line = 0

    for number, line in enumerate(unfold_lines(text), start=1):
        if not line.strip():
            continue
        content = parse_content_line(line, number)
        if content.name == "BEGIN":
            component = content.value.strip().upper()
            if component == "VEVENT":
                if "VEVENT" in stack:
                    raise ICalParseError(f"line {number}: nested VEVENT")
                fields = {}
                event_line = number
            stack.append(component)
        elif content.name == "END":
            component = content.value.strip().upper()
            if not stack or stack[-1] != component:
                raise ICalParseError(f"line {number}: unexpected END:{component}")
            stack.pop()
            if component == "VEVENT":
                events.append(_build_event(fields, event_line))
        elif stack and stack[-1] == "VEVENT" and content.name in _TRACKED:
            if content.name in fields:
                raise ICalParseError(f"line {number}: duplicate {content.name} property")
            fields[content.name] = content

    if stack:
        raise ICalParseError(f"unterminated component BEGIN:{stack[-1]}")
    return events


def _build_event(fields: dict[str, ContentLine], line_number: int) -> VEventSummary:
    where = f"VEVENT starting at line {line_number}"
    for required in ("UID", "DTSTART"):
        if required not in fields:
            raise ICalParseError(f"{where}: missing required {required}")
    uid = fields["UID"].value.strip()
    if not uid:
        raise ICalParseError(f"{where}: empty UID")
    try:
        dtstart = parse_utc_datetime(fields["DTSTART"].value, fields["DTSTART"].params)
        dtend = None
        if "DTEND" in fields:
            dtend = parse_utc_datetime(fields["DTEND"].value, fields["DTEND"].params)
        summary = unescape_text(fields["SUMMARY"].value) if "SUMMARY" in fields else None
    except ICalParseError as exc:
        raise ICalParseError(f"{where}: {exc}") from exc
    if dtend is not None and dtend < dtstart:
        raise ICalParseError(f"{where}: DTEND is before DTSTART")
    return VEventSummary(uid=uid, summary=summary, dtstart=dtstart, dtend=dtend)


def _split_unquoted(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for char in text:
        if char == '"':
            in_quotes = not in_quotes
        if char == separator and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return parts
