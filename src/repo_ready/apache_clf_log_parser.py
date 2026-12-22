"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line looks like::

    127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326

Each line becomes a :class:`ClfRecord` holding the client host, a
timezone-aware timestamp, the request method, path and protocol, the status
code and the response size in bytes (``-`` is reported as ``0``).

Parsing is strict and locale independent: month names are matched against a
fixed English table rather than :func:`time.strptime`, so the same input
always yields the same output.  Malformed input raises :class:`ClfParseError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS = {
    name: index
    for index, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}

_LINE_RE = re.compile(
    r'^(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) '
    r'\[(?P<timestamp>[^\]]*)\] '
    r'"(?P<request>(?:[^"\\]|\\.)*)" '
    r'(?P<status>\d{3}) (?P<size>\d+|-)$'
)
_TIMESTAMP_RE = re.compile(
    r"^(?P<day>\d{2})/(?P<month>[A-Za-z]{3})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hour>\d{2})(?P<tz_minute>\d{2})$"
)
_METHOD_RE = re.compile(r"^[A-Z]+$")
_PROTOCOL_RE = re.compile(r"^HTTP/\d+(?:\.\d+)?$")


class ClfParseError(ValueError):
    """Raised when a line is not valid Common Log Format.

    ``line_number`` is the 1-based position of the offending line when the
    error comes from :func:`parse_clf_lines`, otherwise ``None``.
    """

    def __init__(self, message: str, line_number: int | None = None) -> None:
        if line_number is not None:
            message = f"line {line_number}: {message}"
        super().__init__(message)
        self.line_number = line_number


@dataclass(frozen=True)
class ClfRecord:
    """One parsed Common Log Format entry."""

    host: str
    timestamp: datetime
    method: str
    path: str
    protocol: str | None
    status: int
    size: int


def parse_clf_timestamp(value: str) -> datetime:
    """Parse a CLF timestamp such as ``10/Oct/2000:13:55:36 -0700``."""
    match = _TIMESTAMP_RE.match(value)
    if match is None:
        raise ClfParseError(f"invalid timestamp: {value!r}")
    month = _MONTHS.get(match["month"].capitalize())
    if month is None:
        raise ClfParseError(f"invalid month: {match['month']!r}")
    tz_hours, tz_minutes = int(match["tz_hour"]), int(match["tz_minute"])
    if tz_hours > 23 or tz_minutes > 59:
        raise ClfParseError(f"invalid timezone offset in timestamp: {value!r}")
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


def _parse_request(request: str) -> tuple[str, str, str | None]:
    parts = request.split(" ")
    if len(parts) not in (2, 3) or not all(parts):
        raise ClfParseError(f"invalid request line: {request!r}")
    method, path = parts[0], parts[1]
    if _METHOD_RE.match(method) is None:
        raise ClfParseError(f"invalid request method: {method!r}")
    protocol = parts[2] if len(parts) == 3 else None
    if protocol is not None and _PROTOCOL_RE.match(protocol) is None:
        raise ClfParseError(f"invalid request protocol: {protocol!r}")
    return method, path, protocol


def parse_clf_line(line: str) -> ClfRecord:
    """Parse a single CLF line; a trailing newline is ignored."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, not {type(line).__name__}")
    stripped = line.rstrip("\r\n")
    match = _LINE_RE.match(stripped)
    if match is None:
        raise ClfParseError(f"not a Common Log Format line: {stripped!r}")
    status = int(match["status"])
    if not 100 <= status <= 599:
        raise ClfParseError(f"status code out of range: {status}")
    method, path, protocol = _parse_request(match["request"])
    size = 0 if match["size"] == "-" else int(match["size"])
    return ClfRecord(
        host=match["host"],
        timestamp=parse_clf_timestamp(match["timestamp"]),
        method=method,
        path=path,
        protocol=protocol,
        status=status,
        size=size,
    )


def parse_clf_lines(lines: Iterable[str]) -> list[ClfRecord]:
    """Parse many CLF lines in order, skipping blank lines.

    Errors are re-raised with the 1-based number of the offending line.
    """
    records: list[ClfRecord] = []
    for line_number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ClfParseError as exc:
            raise ClfParseError(str(exc), line_number) from exc
    return records
