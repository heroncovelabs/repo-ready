"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line looks like::

    127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326

Each line becomes a :class:`ClfRecord` with the client host, a timezone-aware
timestamp, the request method, path and protocol, the status code and the
response size in bytes.  Following Apache's ``%b`` convention, a size of
``-`` means no body was sent and is reported as ``0``.

Parsing is strict and locale-independent: any malformed field raises
:class:`ClfParseError` (a :class:`ValueError`) naming the offending field.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS = {
    name: number
    for number, name in enumerate(
        (
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ),
        start=1,
    )
}

_LINE_RE = re.compile(
    r"(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) "
    r"\[(?P<timestamp>[^\]]*)\] "
    r'"(?P<request>[^"]*)" '
    r"(?P<status>\S+) (?P<size>\S+)"
)
_TIMESTAMP_RE = re.compile(
    r"(?P<day>\d{2})/(?P<month>[A-Z][a-z]{2})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hour>\d{2})(?P<tz_minute>\d{2})"
)
_METHOD_RE = re.compile(r"[A-Z]+")
_PROTOCOL_RE = re.compile(r"HTTP/\d\.\d")
_STATUS_RE = re.compile(r"[1-5]\d{2}")
_SIZE_RE = re.compile(r"\d+")


class ClfParseError(ValueError):
    """Raised when a line is not valid Apache Common Log Format."""


@dataclass(frozen=True)
class ClfRecord:
    """One parsed Common Log Format entry."""

    host: str
    timestamp: datetime
    method: str
    path: str
    protocol: str
    status: int
    size: int


def parse_timestamp(value: str) -> datetime:
    """Parse a CLF timestamp such as ``10/Oct/2000:13:55:36 -0700``.

    The result is timezone-aware and keeps the offset from the log line.
    """
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise ClfParseError(f"invalid timestamp: {value!r}")
    month = _MONTHS.get(match["month"])
    if month is None:
        raise ClfParseError(f"invalid timestamp month: {match['month']!r}")
    tz_hours = int(match["tz_hour"])
    tz_minutes = int(match["tz_minute"])
    if tz_hours > 23 or tz_minutes > 59:
        raise ClfParseError(f"invalid timestamp offset: {value!r}")
    offset = timedelta(hours=tz_hours, minutes=tz_minutes)
    if match["sign"] == "-":
        offset = -offset
    try:
        return datetime(
            int(match["year"]),
            month,
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            tzinfo=timezone(offset),
        )
    except ValueError as exc:
        raise ClfParseError(f"invalid timestamp: {value!r}") from exc


def parse_clf_line(line: str) -> ClfRecord:
    """Parse a single CLF line; a trailing newline is ignored."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    text = line.rstrip("\r\n")
    match = _LINE_RE.fullmatch(text)
    if match is None:
        raise ClfParseError(f"line is not in Common Log Format: {text!r}")

    request_parts = match["request"].split(" ")
    if len(request_parts) != 3:
        raise ClfParseError(f"invalid request line: {match['request']!r}")
    method, path, protocol = request_parts
    if _METHOD_RE.fullmatch(method) is None:
        raise ClfParseError(f"invalid request method: {method!r}")
    if not path:
        raise ClfParseError("request path is empty")
    if _PROTOCOL_RE.fullmatch(protocol) is None:
        raise ClfParseError(f"invalid request protocol: {protocol!r}")

    status = match["status"]
    if _STATUS_RE.fullmatch(status) is None:
        raise ClfParseError(f"invalid status code: {status!r}")

    size = match["size"]
    if size != "-" and _SIZE_RE.fullmatch(size) is None:
        raise ClfParseError(f"invalid response size: {size!r}")

    return ClfRecord(
        host=match["host"],
        timestamp=parse_timestamp(match["timestamp"]),
        method=method,
        path=path,
        protocol=protocol,
        status=int(status),
        size=0 if size == "-" else int(size),
    )


def parse_clf_lines(lines: Iterable[str]) -> list[ClfRecord]:
    """Parse many CLF lines in order, skipping blank lines.

    Errors are re-raised with the 1-based line number prefixed.
    """
    records: list[ClfRecord] = []
    for number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ClfParseError as exc:
            raise ClfParseError(f"line {number}: {exc}") from exc
    return records
