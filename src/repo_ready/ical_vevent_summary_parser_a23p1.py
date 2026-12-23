"""Parse iCalendar VEVENT blocks into UID / SUMMARY / DTSTART / DTEND summaries.

Lines are unfolded per RFC 5545 (a CRLF or LF followed by a space or tab
continues the previous line).  ``DTSTART`` and ``DTEND`` must be UTC
timestamps of the form ``YYYYMMDDTHHMMSSZ`` and are returned as timezone-aware
datetimes.  Invalid input raises :class:`ICalParseError`.  Only the standard
library is used and output is deterministic (document order).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "ICalParseError",
    "VEventSummary",
    "parse_utc_timestamp",
    "parse_vevents",
    "unfold_lines",
    "unescape_text",
]

_UTC_RE = re.compile(r"^\d{8}T\d{6}Z$")


class ICalParseError(ValueError):
    """Raised when iCalendar input is malformed or incomplete."""


@dataclass(frozen=True)
class VEventSummary:
    uid: str
    summary: str
    dtstart: datetime
    dtend: datetime


def unfold_lines(text: str) -> list[str]:
    """Return logical content lines with RFC 5545 folding removed."""
    if not isinstance(text, str):
        raise ICalParseError("input must be a string")
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise ICalParseError("continuation line without a preceding line")
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return [line for line in lines if line.strip()]


def unescape_text(value: str) -> str:
    """Decode iCalendar TEXT escapes (backslash-n, -comma, -semicolon, -backslash)."""
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            nxt = value[i + 1]
            out.append("\n" if nxt in "nN" else nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_utc_timestamp(value: str) -> datetime:
    """Parse ``YYYYMMDDTHHMMSSZ`` into an aware UTC datetime."""
    if not isinstance(value, str) or not _UTC_RE.match(value):
        raise ICalParseError(f"invalid UTC timestamp: {value!r}")
    try:
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ICalParseError(f"invalid UTC timestamp: {value!r}") from exc


def _split_property(line: str) -> tuple[str, str]:
    head, sep, value = line.partition(":")
    if not sep:
        raise ICalParseError(f"malformed content line: {line!r}")
    name = head.split(";", 1)[0].strip().upper()
    if not name:
        raise ICalParseError(f"malformed content line: {line!r}")
    return name, value


def _build(props: dict[str, str]) -> VEventSummary:
    for key in ("UID", "SUMMARY", "DTSTART", "DTEND"):
        if key not in props:
            raise ICalParseError(f"VEVENT missing {key}")
    uid = props["UID"].strip()
    if not uid:
        raise ICalParseError("VEVENT has empty UID")
    start = parse_utc_timestamp(props["DTSTART"].strip())
    end = parse_utc_timestamp(props["DTEND"].strip())
    if end < start:
        raise ICalParseError("DTEND is before DTSTART")
    return VEventSummary(
        uid=uid,
        summary=unescape_text(props["SUMMARY"]),
        dtstart=start,
        dtend=end,
    )


def parse_vevents(text: str) -> list[VEventSummary]:
    """Parse every VEVENT in ``text``; nested components are ignored."""
    events: list[VEventSummary] = []
    props: dict[str, str] | None = None
    depth = 0  # nested components (e.g. VALARM) inside the current VEVENT
    for line in unfold_lines(text):
        upper = line.strip().upper()
        if props is None:
            if upper == "BEGIN:VEVENT":
                props = {}
                depth = 0
            elif upper == "END:VEVENT":
                raise ICalParseError("END:VEVENT without BEGIN:VEVENT")
            continue
        if upper == "BEGIN:VEVENT":
            raise ICalParseError("nested BEGIN:VEVENT")
        if upper.startswith("BEGIN:"):
            depth += 1
            continue
        if upper == "END:VEVENT":
            if depth:
                raise ICalParseError("unterminated nested component in VEVENT")
            events.append(_build(props))
            props = None
            continue
        if upper.startswith("END:"):
            if not depth:
                raise ICalParseError(f"unexpected {line.strip()}")
            depth -= 1
            continue
        if depth:
            continue
        name, value = _split_property(line)
        if name in ("UID", "SUMMARY", "DTSTART", "DTEND"):
            if name in props:
                raise ICalParseError(f"duplicate {name} in VEVENT")
            props[name] = value
    if props is not None:
        raise ICalParseError("unterminated VEVENT")
    return events
