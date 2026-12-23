"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line looks like::

    127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /apache_pb.gif HTTP/1.0" 200 2326

Each valid line becomes a :class:`LogRecord` holding the client host, the
timezone-aware timestamp, the request method and path, the integer status code
and the response size in bytes (``None`` when Apache logged ``-``).

Parsing is strict and deterministic: no locale-dependent calendar lookups, no
I/O, and no regular expression that can backtrack catastrophically.  Invalid
input raises :class:`ValueError` (or :class:`TypeError` for non-string input).
Error messages describe the problem but never echo the offending line, so
request data does not leak into logs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_CLF_RE = re.compile(
    r"\A(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) "
    r"\[(?P<timestamp>[^\]]+)\] "
    r'"(?P<request>[^"]*)" '
    r"(?P<status>\d{3}) (?P<size>\d+|-)\Z"
)
_TIMESTAMP_RE = re.compile(
    r"\A(?P<day>\d{2})/(?P<month>[A-Za-z]{3})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hours>\d{2})(?P<tz_minutes>\d{2})\Z"
)
_METHOD_RE = re.compile(r"\A[A-Za-z]+\Z")
_MONTHS = {
    name: index
    for index, name in enumerate(
        (
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ),
        start=1,
    )
}
_MIN_STATUS = 100
_MAX_STATUS = 599


@dataclass(frozen=True)
class LogRecord:
    """One parsed Common Log Format entry.

    ``timestamp`` is timezone-aware.  ``size`` is the number of response bytes,
    or ``None`` when the log recorded ``-`` (no body was sent).
    """

    host: str
    timestamp: datetime
    method: str
    path: str
    status: int
    size: int | None


def _parse_timestamp(text: str) -> datetime:
    """Parse ``10/Oct/2000:13:55:36 -0700`` into an aware datetime."""
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise ValueError("malformed CLF timestamp")
    month = _MONTHS.get(match.group("month").capitalize())
    if month is None:
        raise ValueError("unknown month in CLF timestamp")
    tz_minutes = int(match.group("tz_minutes"))
    if tz_minutes >= 60:
        raise ValueError("invalid UTC offset in CLF timestamp")
    offset = timedelta(hours=int(match.group("tz_hours")), minutes=tz_minutes)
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
        raise ValueError("out-of-range value in CLF timestamp") from None


def _parse_request(text: str) -> tuple[str, str]:
    """Split a request line into ``(method, path)``.

    Accepts ``METHOD PATH`` or ``METHOD PATH PROTOCOL``; the protocol is
    ignored.  Apache logs ``-`` for requests it could not read, which is
    rejected here.
    """
    parts = text.split(" ")
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError("malformed CLF request line")
    method, path = parts[0], parts[1]
    if _METHOD_RE.match(method) is None:
        raise ValueError("invalid HTTP method in CLF request line")
    return method, path


def parse_clf_line(line: str) -> LogRecord:
    """Parse a single Apache Common Log Format line.

    Trailing newline characters are tolerated; any other surrounding
    whitespace makes the line malformed.

    Raises:
        TypeError: if ``line`` is not a string.
        ValueError: if the line is not a well-formed CLF entry, the status is
            outside 100-599, the size is negative, or the timestamp is invalid.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    text = line.rstrip("\r\n")
    match = _CLF_RE.match(text)
    if match is None:
        raise ValueError("malformed Common Log Format line")

    method, path = _parse_request(match.group("request"))
    status = int(match.group("status"))
    if not _MIN_STATUS <= status <= _MAX_STATUS:
        raise ValueError("HTTP status code out of range")
    size_text = match.group("size")
    size = None if size_text == "-" else int(size_text)

    return LogRecord(
        host=match.group("host"),
        timestamp=_parse_timestamp(match.group("timestamp")),
        method=method,
        path=path,
        status=status,
        size=size,
    )


def parse_clf_lines(lines: Iterable[str]) -> list[LogRecord]:
    """Parse many CLF lines, in input order.

    Blank lines (empty or whitespace-only) are skipped.  Any other malformed
    line raises :class:`ValueError` naming its 1-based line number.

    Raises:
        TypeError: if ``lines`` is a string rather than an iterable of lines,
            or if any item is not a string.
    """
    if isinstance(lines, str):
        raise TypeError("lines must be an iterable of str, not a single str")
    records: list[LogRecord] = []
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError("each line must be a str")
        if not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
    return records
