"""Parse iCalendar VEVENT blocks into deterministic summaries.

Handles RFC 5545 line unfolding and extracts UID, SUMMARY, DTSTART and DTEND.
Timestamps must be UTC (``YYYYMMDDTHHMMSSZ``) and are returned as aware
:class:`datetime.datetime` objects.  Invalid input raises :class:`ICalError`.
Properties of nested components (e.g. VALARM) are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

_UTC_RE = re.compile(r"\A\d{8}T\d{6}Z\Z", re.ASCII)
_NAME_RE = re.compile(r"\A[A-Za-z0-9-]+\Z")
_WANTED = frozenset({"UID", "SUMMARY", "DTSTART", "DTEND"})


class ICalError(ValueError):
    """Raised when iCalendar input is malformed or unsupported."""


@dataclass(frozen=True)
class VEvent:
    """Summary of one VEVENT. ``dtend`` is None when absent."""

    uid: str
    summary: str
    dtstart: datetime
    dtend: datetime | None


def unfold_lines(text: str) -> list[str]:
    """Unfold content lines: CRLF/LF followed by a space or tab continues a line."""
    if not isinstance(text, str):
        raise ICalError("input must be a string")
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for line in raw:
        if line[:1] in (" ", "\t"):
            if not lines:
                raise ICalError("continuation line without a preceding line")
            lines[-1] += line[1:]
        else:
            lines.append(line)
    return [ln for ln in lines if ln != ""]


def parse_utc_timestamp(value: str) -> datetime:
    """Parse ``YYYYMMDDTHHMMSSZ`` into an aware UTC datetime."""
    if not isinstance(value, str) or not _UTC_RE.match(value):
        raise ICalError(f"invalid UTC timestamp: {value!r}")
    try:
        parsed = datetime.strptime(value[:-1], "%Y%m%dT%H%M%S")
    except ValueError as exc:
        raise ICalError(f"invalid UTC timestamp: {value!r}") from exc
    return parsed.replace(tzinfo=timezone.utc)


def _unescape(value: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\":
            if i + 1 >= len(value):
                raise ICalError("dangling backslash in text value")
            nxt = value[i + 1]
            if nxt in "nN":
                out.append("\n")
            elif nxt in "\\;,":
                out.append(nxt)
            else:
                raise ICalError(f"invalid escape sequence: \\{nxt}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_line(line: str) -> tuple[str, str, str]:
    head, sep, value = line.partition(":")
    if not sep:
        raise ICalError(f"content line missing ':': {line!r}")
    name, _, params = head.partition(";")
    name = name.strip().upper()
    if not _NAME_RE.match(name):
        raise ICalError(f"invalid property name: {name!r}")
    return name, params, value


def _build(props: dict[str, tuple[str, str]]) -> VEvent:
    for req in ("UID", "SUMMARY", "DTSTART"):
        if req not in props:
            raise ICalError(f"VEVENT missing {req}")
    uid = _unescape(props["UID"][1]).strip()
    if not uid:
        raise ICalError("VEVENT has empty UID")
    for key in ("DTSTART", "DTEND"):
        if key in props and props[key][0]:
            raise ICalError(f"{key} parameters are not supported (UTC only)")
    start = parse_utc_timestamp(props["DTSTART"][1].strip())
    end = None
    if "DTEND" in props:
        end = parse_utc_timestamp(props["DTEND"][1].strip())
        if end < start:
            raise ICalError("DTEND is before DTSTART")
    return VEvent(uid, _unescape(props["SUMMARY"][1]), start, end)


def parse_vevents(text: str) -> list[VEvent]:
    """Return all VEVENTs in document order; raise ICalError on bad input."""
    events: list[VEvent] = []
    props: dict[str, tuple[str, str]] | None = None
    depth = 0  # nesting depth inside the current VEVENT
    for line in unfold_lines(text):
        name, params, value = _split_line(line)
        if name == "BEGIN":
            comp = value.strip().upper()
            if props is None:
                if comp == "VEVENT":
                    props = {}
            elif comp == "VEVENT":
                raise ICalError("nested VEVENT")
            else:
                depth += 1
        elif name == "END":
            comp = value.strip().upper()
            if props is None:
                if comp == "VEVENT":
                    raise ICalError("END:VEVENT without BEGIN")
            elif depth:
                depth -= 1
            elif comp == "VEVENT":
                events.append(_build(props))
                props = None
            else:
                raise ICalError(f"unexpected END:{comp} inside VEVENT")
        elif props is not None and depth == 0 and name in _WANTED:
            if name in props:
                raise ICalError(f"duplicate {name} in VEVENT")
            props[name] = (params, value)
    if props is not None:
        raise ICalError("unterminated VEVENT")
    return events
