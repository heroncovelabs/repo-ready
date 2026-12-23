"""Parse Apache Common Log Format lines into typed records.

Line format::

    host ident authuser [dd/Mon/yyyy:HH:MM:SS +zzzz] "METHOD path PROTO" status bytes

Invalid input raises :class:`ClfParseError` (a :class:`ValueError`).  A size of
``-`` is represented as ``None``.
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
    r'\[(?P<ts>[^\]]*)\] '
    r'"(?P<request>[^"]*)" '
    r'(?P<status>\S+) (?P<size>\S+)$'
)
_TS_RE = re.compile(
    r"^(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) ([+-])(\d{2})(\d{2})$"
)
_METHOD_RE = re.compile(r"^[A-Z]+$")


class ClfParseError(ValueError):
    """Raised when a log line is not valid Common Log Format."""


@dataclass(frozen=True)
class ClfRecord:
    host: str
    timestamp: datetime
    method: str
    path: str
    status: int
    size: int | None


def parse_timestamp(text: str) -> datetime:
    """Parse ``dd/Mon/yyyy:HH:MM:SS +zzzz`` into an aware datetime."""
    if not isinstance(text, str):
        raise ClfParseError("timestamp must be a string")
    match = _TS_RE.match(text)
    if match is None:
        raise ClfParseError(f"invalid timestamp: {text!r}")
    day, mon, year, hour, minute, second, sign, tzh, tzm = match.groups()
    month = _MONTHS.get(mon)
    if month is None:
        raise ClfParseError(f"invalid month in timestamp: {text!r}")
    if int(tzm) > 59 or int(tzh) > 23:
        raise ClfParseError(f"invalid timezone offset in timestamp: {text!r}")
    offset = timedelta(hours=int(tzh), minutes=int(tzm))
    if sign == "-":
        offset = -offset
    try:
        return datetime(
            int(year), month, int(day), int(hour), int(minute), int(second),
            tzinfo=timezone(offset),
        )
    except ValueError as exc:
        raise ClfParseError(f"invalid timestamp: {text!r}") from exc


def parse_line(line: str) -> ClfRecord:
    """Parse one CLF line (a trailing newline is tolerated)."""
    if not isinstance(line, str):
        raise ClfParseError("line must be a string")
    match = _LINE_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise ClfParseError(f"malformed log line: {line!r}")

    parts = match.group("request").split(" ")
    if len(parts) != 3 or not all(parts):
        raise ClfParseError(f"malformed request: {match.group('request')!r}")
    method, path, protocol = parts
    if not _METHOD_RE.match(method):
        raise ClfParseError(f"invalid method: {method!r}")
    if not protocol.startswith("HTTP/"):
        raise ClfParseError(f"invalid protocol: {protocol!r}")

    status_text = match.group("status")
    if not (status_text.isascii() and status_text.isdigit() and len(status_text) == 3):
        raise ClfParseError(f"invalid status code: {status_text!r}")
    status = int(status_text)
    if not 100 <= status <= 599:
        raise ClfParseError(f"status code out of range: {status}")

    size_text = match.group("size")
    size: int | None
    if size_text == "-":
        size = None
    elif size_text.isascii() and size_text.isdigit():
        size = int(size_text)
    else:
        raise ClfParseError(f"invalid byte size: {size_text!r}")

    return ClfRecord(
        host=match.group("host"),
        timestamp=parse_timestamp(match.group("ts")),
        method=method,
        path=path,
        status=status,
        size=size,
    )


def parse_lines(lines: Iterable[str]) -> list[ClfRecord]:
    """Parse many lines in order; blank lines are an error."""
    records: list[ClfRecord] = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(parse_line(line))
        except ClfParseError as exc:
            raise ClfParseError(f"line {number}: {exc}") from exc
    return records
