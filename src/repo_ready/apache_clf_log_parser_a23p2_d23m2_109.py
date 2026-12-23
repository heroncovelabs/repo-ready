"""Parse Apache Common Log Format (CLF) lines into typed records.

A CLF line looks like::

    127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /a.gif HTTP/1.0" 200 2326

Each line becomes a :class:`ClfRecord` holding the host, optional ident and
user, a timezone-aware timestamp, the request method, path and protocol, the
status code and the response size in bytes.  Following Apache's ``%b``
convention, a size of ``-`` means no body was sent and is reported as ``0``.

Month names are matched against a fixed English table rather than through
:func:`time.strptime`, so parsing does not depend on the process locale.
Malformed input raises :class:`ClfParseError`; nothing is silently skipped
except blank lines when parsing several lines at once.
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
    r"^(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) "
    r"\[(?P<timestamp>[^\]]+)\] "
    r'"(?P<request>(?:[^"\\]|\\.)*)" '
    r"(?P<status>\S+) (?P<size>\S+)$"
)
_TIMESTAMP_RE = re.compile(
    r"^(?P<day>\d{2})/(?P<month>[A-Za-z]{3})/(?P<year>\d{4})"
    r":(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r" (?P<sign>[+-])(?P<tz_hour>\d{2})(?P<tz_minute>\d{2})$"
)
_METHOD_RE = re.compile(r"^[A-Z][A-Z0-9_-]*$")
_PROTOCOL_RE = re.compile(r"^HTTP/\d+(?:\.\d+)?$")


class ClfParseError(ValueError):
    """Raised when a line is not valid Common Log Format."""


@dataclass(frozen=True)
class ClfRecord:
    """One parsed Common Log Format entry.

    ``ident`` and ``user`` are ``None`` when logged as ``-``.  ``protocol``
    is ``None`` for HTTP/0.9 style requests that omit it.
    """

    host: str
    ident: str | None
    user: str | None
    timestamp: datetime
    method: str
    path: str
    protocol: str | None
    status: int
    size: int


def _optional(field: str) -> str | None:
    return None if field == "-" else field


def parse_clf_timestamp(text: str) -> datetime:
    """Parse a CLF timestamp such as ``10/Oct/2000:13:55:36 -0700``.

    Returns a timezone-aware :class:`~datetime.datetime`.
    """
    match = _TIMESTAMP_RE.match(text)
    if match is None:
        raise ClfParseError(f"invalid timestamp: {text!r}")
    month = _MONTHS.get(match["month"])
    if month is None:
        raise ClfParseError(f"invalid month in timestamp: {text!r}")
    tz_hours = int(match["tz_hour"])
    tz_minutes = int(match["tz_minute"])
    if tz_hours > 23 or tz_minutes > 59:
        raise ClfParseError(f"invalid UTC offset in timestamp: {text!r}")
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
        raise ClfParseError(f"invalid timestamp: {text!r}") from exc


def _parse_request(text: str) -> tuple[str, str, str | None]:
    parts = text.split(" ")
    if len(parts) not in (2, 3) or not all(parts):
        raise ClfParseError(f"invalid request line: {text!r}")
    method, path = parts[0], parts[1]
    if _METHOD_RE.match(method) is None:
        raise ClfParseError(f"invalid request method: {method!r}")
    protocol = parts[2] if len(parts) == 3 else None
    if protocol is not None and _PROTOCOL_RE.match(protocol) is None:
        raise ClfParseError(f"invalid request protocol: {protocol!r}")
    return method, path, protocol


def _parse_status(text: str) -> int:
    if not (len(text) == 3 and text.isascii() and text.isdigit()):
        raise ClfParseError(f"invalid status code: {text!r}")
    status = int(text)
    if not 100 <= status <= 599:
        raise ClfParseError(f"status code out of range: {status}")
    return status


def _parse_size(text: str) -> int:
    if text == "-":
        return 0
    if not (text.isascii() and text.isdigit()):
        raise ClfParseError(f"invalid byte size: {text!r}")
    return int(text)


def parse_clf_line(line: str) -> ClfRecord:
    """Parse a single Common Log Format line into a :class:`ClfRecord`.

    A trailing newline is tolerated; any other deviation from the format
    raises :class:`ClfParseError`.
    """
    if not isinstance(line, str):
        raise ClfParseError(f"line must be a str, got {type(line).__name__}")
    match = _LINE_RE.match(line.rstrip("\r\n"))
    if match is None:
        raise ClfParseError(f"line is not in Common Log Format: {line!r}")
    method, path, protocol = _parse_request(match["request"])
    return ClfRecord(
        host=match["host"],
        ident=_optional(match["ident"]),
        user=_optional(match["user"]),
        timestamp=parse_clf_timestamp(match["timestamp"]),
        method=method,
        path=path,
        protocol=protocol,
        status=_parse_status(match["status"]),
        size=_parse_size(match["size"]),
    )


def parse_clf_lines(lines: Iterable[str]) -> list[ClfRecord]:
    """Parse many lines in order, skipping blank ones.

    The first malformed line raises :class:`ClfParseError` whose message is
    prefixed with its 1-based line number.
    """
    records: list[ClfRecord] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ClfParseError as exc:
            raise ClfParseError(f"line {number}: {exc}") from exc
    return records
