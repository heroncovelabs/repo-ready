"""Parse Apache Common Log Format lines into typed records.

Format: ``host ident user [dd/Mon/yyyy:HH:MM:SS +zzzz] "METHOD path PROTO" status bytes``.
A ``-`` byte size is returned as ``None``. Any malformed line raises
:class:`LogParseError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS = {
    m: i
    for i, m in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}

_LINE_RE = re.compile(
    r"(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) "
    r"\[(?P<ts>[^\]]*)\] "
    r'"(?P<request>[^"]*)" '
    r"(?P<status>\d+) (?P<size>\d+|-)"
)
_TS_RE = re.compile(
    r"(\d{2})/([A-Za-z]{3})/(\d{4}):(\d{2}):(\d{2}):(\d{2}) ([+-])(\d{2})(\d{2})"
)
_METHOD_RE = re.compile(r"[A-Z]+")


class LogParseError(ValueError):
    """Raised when a log line is not valid Common Log Format."""


@dataclass(frozen=True)
class LogRecord:
    host: str
    ident: str
    user: str
    timestamp: datetime
    method: str
    path: str
    protocol: str
    status: int
    size: int | None


def parse_timestamp(text: str) -> datetime:
    """Parse ``10/Oct/2000:13:55:36 -0700`` into an aware datetime."""
    if not isinstance(text, str):
        raise LogParseError("timestamp must be a string")
    m = _TS_RE.fullmatch(text)
    if m is None or m.group(2) not in _MONTHS:
        raise LogParseError(f"invalid timestamp: {text!r}")
    day, _, year, hh, mm, ss = (int(m.group(i)) if i != 2 else 0 for i in range(1, 7))
    oh, om = int(m.group(8)), int(m.group(9))
    if oh > 23 or om > 59:
        raise LogParseError(f"invalid timezone offset: {text!r}")
    delta = timedelta(hours=oh, minutes=om)
    if m.group(7) == "-":
        delta = -delta
    try:
        return datetime(year, _MONTHS[m.group(2)], day, hh, mm, ss, tzinfo=timezone(delta))
    except ValueError as exc:
        raise LogParseError(f"invalid timestamp: {text!r}") from exc


def parse_line(line: str) -> LogRecord:
    """Parse one log line into a :class:`LogRecord`."""
    if not isinstance(line, str):
        raise LogParseError("line must be a string")
    m = _LINE_RE.fullmatch(line.strip("\r\n"))
    if m is None:
        raise LogParseError(f"malformed log line: {line!r}")
    parts = m.group("request").split(" ")
    if len(parts) != 3 or not all(parts):
        raise LogParseError(f"invalid request line: {m.group('request')!r}")
    method, path, protocol = parts
    if _METHOD_RE.fullmatch(method) is None:
        raise LogParseError(f"invalid method: {method!r}")
    if not protocol.startswith("HTTP/"):
        raise LogParseError(f"invalid protocol: {protocol!r}")
    status = int(m.group("status"))
    if not 100 <= status <= 599 or len(m.group("status")) != 3:
        raise LogParseError(f"invalid status code: {m.group('status')!r}")
    size_text = m.group("size")
    return LogRecord(
        host=m.group("host"),
        ident=m.group("ident"),
        user=m.group("user"),
        timestamp=parse_timestamp(m.group("ts")),
        method=method,
        path=path,
        protocol=protocol,
        status=status,
        size=None if size_text == "-" else int(size_text),
    )


def parse_lines(lines: Iterable[str]) -> list[LogRecord]:
    """Parse many lines; blank lines are rejected. Errors name the line number."""
    records: list[LogRecord] = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(parse_line(line))
        except LogParseError as exc:
            raise LogParseError(f"line {number}: {exc}") from exc
    return records
