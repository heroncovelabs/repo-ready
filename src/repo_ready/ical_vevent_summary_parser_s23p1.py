"""Extract a deterministic summary of the VEVENT blocks in iCalendar text.

:func:`parse_vevents` unfolds content lines (RFC 5545 section 3.1) and returns
one :class:`VEventSummary` per ``VEVENT``, in document order, holding its
``UID``, ``SUMMARY``, ``DTSTART`` and ``DTEND``.

Only UTC date-times (``19980118T230000Z``) are supported for ``DTSTART`` and
``DTEND``.  Floating times, ``TZID`` times and ``DATE`` values are rejected
rather than guessed at.  Properties of components nested in an event (such as
``VALARM``) and all other properties are ignored.  Error messages give line
numbers but never include calendar content.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_EVENT = "VEVENT"
_WANTED = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})

# Not str.splitlines(): it also breaks on characters that are legal in values.
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
# name *(";" param) ":" value, where quoted parameter text may hold ";" and ":".
_CONTENT_LINE_RE = re.compile(
    r'(?P<name>[A-Za-z0-9-]+)(?P<params>(?:;(?:"[^"]*"|[^":;])*)*):(?P<value>.*)',
    re.DOTALL,
)
_PARAM_RE = re.compile(r';((?:"[^"]*"|[^";])*)')
_UTC_RE = re.compile(r"([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{2})([0-9]{2})([0-9]{2})Z")
_ESCAPE_RE = re.compile(r"\\([\\;,nN])")


@dataclass(frozen=True)
class VEventSummary:
    """The extracted fields of one ``VEVENT``; absent properties are ``None``.

    ``dtstart`` and ``dtend`` are timezone-aware UTC datetimes.  ``uid`` and
    ``summary`` have their iCalendar text escapes decoded.
    """

    uid: str | None
    summary: str | None
    dtstart: datetime | None
    dtend: datetime | None


def _unfold(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first physical line number, unfolded line)`` pairs."""
    start = 0
    parts: list[str] = []
    for number, line in enumerate(_LINE_BREAK_RE.split(text), start=1):
        if line.startswith((" ", "\t")):
            if not parts:
                raise ValueError(f"continuation without a content line at line {number}")
            parts.append(line[1:])
            continue
        if parts:
            yield start, "".join(parts)
        start, parts = number, [line]
    if parts:
        yield start, "".join(parts)


def _unescape(value: str) -> str:
    """Decode the TEXT escapes of RFC 5545 section 3.3.11."""
    return _ESCAPE_RE.sub(
        lambda match: "\n" if match[1] in "nN" else match[1], value
    )


def _parse_utc(name: str, params: str, value: str, number: int) -> datetime:
    """Parse a UTC ``DATE-TIME`` property value."""
    for param in _PARAM_RE.findall(params):
        key, _, setting = param.partition("=")
        key = key.upper()
        if key == "TZID" or (key == "VALUE" and setting.upper() != "DATE-TIME"):
            raise ValueError(f"{name} is not a UTC date-time at line {number}")
    match = _UTC_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"{name} is not a UTC date-time at line {number}")
    try:
        return datetime(*map(int, match.groups()), tzinfo=timezone.utc)
    except ValueError:
        raise ValueError(f"{name} is out of range at line {number}") from None


def _build_event(properties: dict[str, tuple[int, str, str]]) -> VEventSummary:
    """Convert the raw ``name -> (line, params, value)`` map of one event."""

    def text(name: str) -> str | None:
        return _unescape(properties[name][2]) if name in properties else None

    def timestamp(name: str) -> datetime | None:
        if name not in properties:
            return None
        number, params, value = properties[name]
        return _parse_utc(name, params, value, number)

    return VEventSummary(
        uid=text("UID"),
        summary=text("SUMMARY"),
        dtstart=timestamp("DTSTART"),
        dtend=timestamp("DTEND"),
    )


def parse_vevents(ical_text: str) -> tuple[VEventSummary, ...]:
    """Parse every ``VEVENT`` in ``ical_text``, in document order.

    Events may appear inside a ``VCALENDAR`` or on their own.  CRLF, LF and CR
    line endings are accepted, property and component names are matched
    case-insensitively, and a leading byte order mark and blank lines are
    ignored.  Input without events yields an empty tuple.

    Raises:
        TypeError: if ``ical_text`` is not a string.
        ValueError: on a malformed content line or folding, unbalanced
            ``BEGIN``/``END``, a ``VEVENT`` nested in another, a repeated
            extracted property, or a ``DTSTART``/``DTEND`` that is not a valid
            UTC date-time.
    """
    if not isinstance(ical_text, str):
        raise TypeError("ical_text must be a str")

    events: list[VEventSummary] = []
    components: list[str] = []
    properties: dict[str, tuple[int, str, str]] = {}

    for number, line in _unfold(ical_text.removeprefix(_BOM)):
        if not line:
            continue
        match = _CONTENT_LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"malformed content line at line {number}")
        name = match["name"].upper()

        if name == "BEGIN":
            component = match["value"].upper()
            if component == _EVENT:
                if _EVENT in components:
                    raise ValueError(f"nested VEVENT at line {number}")
                properties = {}
            components.append(component)
        elif name == "END":
            component = match["value"].upper()
            if not components or components[-1] != component:
                raise ValueError(f"unmatched END at line {number}")
            components.pop()
            if component == _EVENT:
                events.append(_build_event(properties))
        elif name in _WANTED and components and components[-1] == _EVENT:
            if name in properties:
                raise ValueError(f"repeated {name} at line {number}")
            properties[name] = (number, match["params"], match["value"])

    if components:
        raise ValueError("unterminated component at end of input")
    return tuple(events)
