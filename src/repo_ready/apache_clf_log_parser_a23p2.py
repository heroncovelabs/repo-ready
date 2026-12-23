"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line looks like::

    127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326

Each line becomes a :class:`ClfRecord` with the client host, a timezone-aware
timestamp, the request method, path and protocol, the status code and the
response size in bytes (``None`` when the log records ``-``).

Month names are mapped explicitly rather than through :func:`time.strptime`,
so parsing does not depend on the process locale.  Error messages describe
the offending field but never echo line content, so query strings or tokens
in request paths do not leak into exceptions.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS = {
    name: number
    for number, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}

_LINE_RE = re.compile(
    r"^(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) "
    r"\[(?P<timestamp>[^\]]*)\] "
    r'"(?P<request>[^"]*)" '
    r"(?P<status>\S+) (?P<size>\S+)$"
)
_TIMESTAMP_RE = re.compile(
    r"^(?P<day>\d{2})/(?P<month>[A-Za-z]{3})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hours>\d{2})(?P<tz_minutes>\d{2})$"
)
_METHOD_RE = re.compile(r"^[A-Z]+$")
_PROTOCOL_RE = re.compile(r"^HTTP/\d+(?:\.\d+)?$")
_STATUS_RE = re.compile(r"^[1-5]\d{2}$")
_SIZE_RE = re.compile(r"^\d+$")


class ClfParseError(ValueError):
    """Raised when a line is not valid Common Log Format.

    ``line_number`` is the 1-based position of the line when it was parsed
    through :func:`parse_clf_lines`, and ``None`` for a single line.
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
    size: int | None


def _parse_timestamp(text: str) -> datetime:
    """Parse ``dd/Mon/yyyy:HH:MM:SS +zzzz`` into an aware datetime."""
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise ClfParseError("malformed timestamp")
    month = _MONTHS.get(match.group("month"))
    if month is None:
        raise ClfParseError("unknown month in timestamp")

    tz_hours = int(match.group("tz_hours"))
    tz_minutes = int(match.group("tz_minutes"))
    if tz_hours > 23 or tz_minutes > 59:
        raise ClfParseError("invalid timezone offset in timestamp")
    offset = timedelta(hours=tz_hours, minutes=tz_minutes)
    if match.group("sign") == "-":
        offset = -offset

    try:
        return datetime(
            int(match.group("year")),
            month,
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            tzinfo=timezone(offset),
        )
    except ValueError:
        raise ClfParseError("invalid date or time in timestamp") from None


def _parse_request(text: str) -> tuple[str, str, str | None]:
    """Split a request line into method, path and optional protocol."""
    parts = text.split(" ")
    if len(parts) not in (2, 3) or not all(parts):
        raise ClfParseError("malformed request line")
    method, path = parts[0], parts[1]
    if not _METHOD_RE.match(method):
        raise ClfParseError("invalid request method")
    protocol = parts[2] if len(parts) == 3 else None
    if protocol is not None and not _PROTOCOL_RE.match(protocol):
        raise ClfParseError("invalid request protocol")
    return method, path, protocol


def parse_clf_line(line: str) -> ClfRecord:
    """Parse a single Common Log Format line into a :class:`ClfRecord`.

    A trailing line break is ignored.  The request line may omit the
    protocol (HTTP/0.9 style), in which case ``protocol`` is ``None``.  A
    size of ``-`` means no body was sent and yields ``size=None``.

    Raises:
        TypeError: if ``line`` is not a string.
        ClfParseError: if the line is not valid Common Log Format.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    match = _LINE_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise ClfParseError("line does not match Common Log Format")

    timestamp = _parse_timestamp(match.group("timestamp"))
    method, path, protocol = _parse_request(match.group("request"))

    status_text = match.group("status")
    if not _STATUS_RE.match(status_text):
        raise ClfParseError("status code must be a number from 100 to 599")

    size_text = match.group("size")
    if size_text == "-":
        size = None
    elif _SIZE_RE.match(size_text):
        size = int(size_text)
    else:
        raise ClfParseError("byte size must be a non-negative integer or '-'")

    return ClfRecord(
        host=match.group("host"),
        timestamp=timestamp,
        method=method,
        path=path,
        protocol=protocol,
        status=int(status_text),
        size=size,
    )


def parse_clf_lines(lines: Iterable[str]) -> list[ClfRecord]:
    """Parse many Common Log Format lines, preserving input order.

    Blank or whitespace-only lines are skipped.  Parsing stops at the first
    invalid line.

    Raises:
        TypeError: if ``lines`` is a bare string or yields a non-string.
        ClfParseError: if a line is invalid; ``line_number`` is 1-based.
    """
    if isinstance(lines, str):
        raise TypeError("lines must be an iterable of str, not a str")
    records: list[ClfRecord] = []
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {line_number} must be a str")
        if not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ClfParseError as exc:
            raise ClfParseError(str(exc), line_number) from None
    return records
