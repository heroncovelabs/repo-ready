"""Parse iCalendar VEVENT blocks into UID, SUMMARY, DTSTART and DTEND summaries.

Content lines are unfolded per RFC 5545 (a line starting with a space or tab
continues the previous line). Only the properties ``UID``, ``SUMMARY``,
``DTSTART`` and ``DTEND`` are read, and only when they sit directly inside a
``VEVENT`` component; nested components such as ``VALARM`` are skipped.

Date-times are converted to timezone-aware UTC datetimes:

* ``...Z`` values are taken as UTC.
* ``TZID`` parameters are resolved with :mod:`zoneinfo`.
* Floating values without ``Z`` or ``TZID`` and ``VALUE=DATE`` values are
  interpreted as UTC (a date becomes midnight UTC).

Malformed input raises :class:`ICalParseError`, a ``ValueError`` subclass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

__all__ = ["ICalParseError", "VEventSummary", "parse_vevents", "unfold_lines"]

_TRACKED = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})
_LINE_BREAK_RE = re.compile(r"\r?\n")
_DATE_RE = re.compile(
    r"\A(\d{4})(\d{2})(\d{2})(?:T(\d{2})(\d{2})(\d{2})(Z)?)?\Z"
)
_UNESCAPE_RE = re.compile(r"\\([\\;,nN])")
_UNESCAPE_MAP = {"\\": "\\", ";": ";", ",": ",", "n": "\n", "N": "\n"}

_Property = tuple[str, dict[str, str]]


class ICalParseError(ValueError):
    """Raised when iCalendar content is malformed."""


@dataclass(frozen=True)
class VEventSummary:
    """Selected properties of one VEVENT; missing properties are ``None``."""

    uid: str | None
    summary: str | None
    dtstart: datetime | None
    dtend: datetime | None


def unfold_lines(text: str) -> list[str]:
    """Split iCalendar text into content lines, joining folded continuations."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    lines: list[str] = []
    for raw in _LINE_BREAK_RE.split(text):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise ICalParseError("continuation line without a preceding line")
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return lines


def _split_unquoted(value: str, sep: str, maxsplit: int = -1) -> list[str]:
    """Split on ``sep`` occurring outside double quotes (at most ``maxsplit``)."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for ch in value:
        if ch == '"':
            in_quotes = not in_quotes
        if ch == sep and not in_quotes and (maxsplit < 0 or len(parts) < maxsplit):
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _split_property(line: str) -> tuple[str, dict[str, str], str]:
    """Return the upper-cased name, the parameters and the raw value of a line."""
    pieces = _split_unquoted(line, ":", maxsplit=1)
    if len(pieces) != 2:
        raise ICalParseError(f"missing ':' in content line: {line!r}")
    head, value = pieces
    fields = _split_unquoted(head, ";")
    name = fields[0].strip().upper()
    if not name:
        raise ICalParseError(f"empty property name in content line: {line!r}")
    params: dict[str, str] = {}
    for field in fields[1:]:
        key, eq, param_value = field.partition("=")
        if not eq or not key.strip():
            raise ICalParseError(f"malformed parameter in content line: {line!r}")
        params[key.strip().upper()] = param_value.strip().strip('"')
    return name, params, value


def _unescape(value: str) -> str:
    return _UNESCAPE_RE.sub(lambda m: _UNESCAPE_MAP[m.group(1)], value)


def _parse_datetime(name: str, prop: _Property) -> datetime:
    value, params = prop
    match = _DATE_RE.match(value)
    if match is None:
        raise ICalParseError(f"invalid {name} value: {value!r}")
    year, month, day, hour, minute, second, zulu = match.groups()
    try:
        naive = datetime(
            int(year),
            int(month),
            int(day),
            int(hour or 0),
            int(minute or 0),
            int(second or 0),
        )
    except ValueError as exc:
        raise ICalParseError(f"invalid {name} value: {value!r}") from exc
    if zulu or "TZID" not in params:
        zone = timezone.utc
    else:
        try:
            zone = ZoneInfo(params["TZID"])
        except (KeyError, ValueError) as exc:
            raise ICalParseError(
                f"unknown TZID for {name}: {params['TZID']!r}"
            ) from exc
    return naive.replace(tzinfo=zone).astimezone(timezone.utc)


def _build_event(props: dict[str, _Property]) -> VEventSummary:
    def text(name: str) -> str | None:
        prop = props.get(name)
        return None if prop is None else _unescape(prop[0])

    def when(name: str) -> datetime | None:
        prop = props.get(name)
        return None if prop is None else _parse_datetime(name, prop)

    return VEventSummary(
        uid=text("UID"),
        summary=text("SUMMARY"),
        dtstart=when("DTSTART"),
        dtend=when("DTEND"),
    )


def parse_vevents(text: str) -> list[VEventSummary]:
    """Return one :class:`VEventSummary` per VEVENT in ``text``, in order.

    Components other than VEVENT are ignored. Raises :class:`ICalParseError`
    for unbalanced BEGIN/END lines, duplicated tracked properties inside one
    VEVENT, malformed content lines and invalid date-times.
    """
    events: list[VEventSummary] = []
    stack: list[str] = []
    props: dict[str, _Property] = {}
    for line in unfold_lines(text):
        if not line.strip():
            continue
        name, params, value = _split_property(line)
        component = value.strip().upper()
        if name == "BEGIN":
            if component == "VEVENT" and "VEVENT" in stack:
                raise ICalParseError("VEVENT nested inside VEVENT")
            stack.append(component)
            if component == "VEVENT":
                props = {}
        elif name == "END":
            if not stack:
                raise ICalParseError(f"END:{component} without BEGIN")
            if stack[-1] != component:
                raise ICalParseError(
                    f"END:{component} does not match BEGIN:{stack[-1]}"
                )
            stack.pop()
            if component == "VEVENT":
                events.append(_build_event(props))
        elif stack and stack[-1] == "VEVENT" and name in _TRACKED:
            if name in props:
                raise ICalParseError(f"duplicate {name} in VEVENT")
            props[name] = (value, params)
    if stack:
        raise ICalParseError(f"unterminated BEGIN:{stack[-1]}")
    return events
