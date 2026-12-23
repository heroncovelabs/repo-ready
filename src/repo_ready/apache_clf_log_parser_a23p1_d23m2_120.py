"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line has the shape::

    host ident authuser [dd/Mon/yyyy:HH:MM:SS +zzzz] "METHOD path[ PROTOCOL]" status bytes

``ident`` and ``authuser`` are read and discarded.  ``bytes`` is ``-`` when the
server sent no body, which is reported as ``size=None``.  Timestamps are
parsed with an explicit English month table so the result does not depend on
the process locale.

:func:`parse_clf_line` raises :class:`ClfParseError` (a ``ValueError``) for
any malformed line.  :func:`parse_clf_lines` applies it to an iterable and
reports the 1-based line number of the first failure.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS: dict[str, int] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

_LINE_RE = re.compile(
    r'\A(?P<host>\S+) \S+ \S+ \[(?P<timestamp>[^\]]*)\] '
    r'"(?P<request>[^"]*)" (?P<status>\S+) (?P<size>\S+)\Z'
)
_TIMESTAMP_RE = re.compile(
    r"\A(?P<day>\d{2})/(?P<month>[A-Za-z]{3})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hours>\d{2})(?P<tz_minutes>\d{2})\Z"
)
_METHOD_RE = re.compile(r"\A[A-Z]+\Z")
_STATUS_RE = re.compile(r"\A\d{3}\Z")
_SIZE_RE = re.compile(r"\A\d+\Z")


class ClfParseError(ValueError):
    """Raised when a Common Log Format line or field is malformed."""


@dataclass(frozen=True)
class LogRecord:
    """One parsed access-log entry.

    ``timestamp`` is timezone-aware.  ``size`` is the response body size in
    bytes, or ``None`` when the log recorded ``-``.
    """

    host: str
    timestamp: datetime
    method: str
    path: str
    status: int
    size: int | None


def _parse_timestamp(raw: str) -> datetime:
    match = _TIMESTAMP_RE.match(raw)
    if match is None:
        raise ClfParseError(f"malformed timestamp: {raw!r}")
    month = _MONTHS.get(match.group("month"))
    if month is None:
        raise ClfParseError(f"unknown month in timestamp: {raw!r}")
    tz_hours = int(match.group("tz_hours"))
    tz_minutes = int(match.group("tz_minutes"))
    if tz_hours > 23 or tz_minutes > 59:
        raise ClfParseError(f"invalid timezone offset in timestamp: {raw!r}")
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
    except ValueError as exc:
        raise ClfParseError(f"invalid timestamp {raw!r}: {exc}") from exc


def _parse_request(raw: str) -> tuple[str, str]:
    parts = raw.split(" ")
    if len(parts) not in (2, 3) or any(part == "" for part in parts):
        raise ClfParseError(f"malformed request line: {raw!r}")
    method, path = parts[0], parts[1]
    if _METHOD_RE.match(method) is None:
        raise ClfParseError(f"invalid HTTP method: {method!r}")
    if not path.startswith("/") and path != "*":
        raise ClfParseError(f"invalid request path: {path!r}")
    return method, path


def _parse_status(raw: str) -> int:
    if _STATUS_RE.match(raw) is None:
        raise ClfParseError(f"invalid status code: {raw!r}")
    status = int(raw)
    if not 100 <= status <= 599:
        raise ClfParseError(f"status code out of range: {status}")
    return status


def _parse_size(raw: str) -> int | None:
    if raw == "-":
        return None
    if _SIZE_RE.match(raw) is None:
        raise ClfParseError(f"invalid response size: {raw!r}")
    return int(raw)


def parse_clf_line(line: str) -> LogRecord:
    """Parse one Common Log Format line into a :class:`LogRecord`.

    Raises :class:`TypeError` if ``line`` is not a ``str`` and
    :class:`ClfParseError` if it is empty or malformed.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    text = line.rstrip("\r\n")
    if not text.strip():
        raise ClfParseError("empty log line")
    match = _LINE_RE.match(text)
    if match is None:
        raise ClfParseError(f"line does not match Common Log Format: {text!r}")
    timestamp = _parse_timestamp(match.group("timestamp"))
    method, path = _parse_request(match.group("request"))
    return LogRecord(
        host=match.group("host"),
        timestamp=timestamp,
        method=method,
        path=path,
        status=_parse_status(match.group("status")),
        size=_parse_size(match.group("size")),
    )


def parse_clf_lines(lines: Iterable[str]) -> list[LogRecord]:
    """Parse every line of ``lines`` and return the records in input order.

    Blank lines are rejected like any other malformed line.  The raised
    :class:`ClfParseError` names the 1-based line number of the failure.
    """
    records: list[LogRecord] = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(parse_clf_line(line))
        except ClfParseError as exc:
            raise ClfParseError(f"line {number}: {exc}") from exc
    return records
