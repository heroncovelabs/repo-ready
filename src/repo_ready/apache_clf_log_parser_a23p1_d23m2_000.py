"""Parse Apache Common Log Format lines into typed records."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List

__all__ = ["ClfParseError", "LogRecord", "parse_line", "parse_lines"]


class ClfParseError(ValueError):
    """Raised when a line is not valid Common Log Format."""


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
    size: int


_LINE_RE = re.compile(
    r'^(?P<host>\S+) (?P<ident>\S+) (?P<user>\S+) '
    r'\[(?P<ts>[^\]]+)\] '
    r'"(?P<request>[^"]*)" '
    r'(?P<status>\d{3}) (?P<size>\d+|-)$'
)
_METHOD_RE = re.compile(r"^[A-Z]+$")


def parse_line(line: str) -> LogRecord:
    """Parse one CLF line; a size of ``-`` becomes 0."""
    if not isinstance(line, str):
        raise ClfParseError("line must be a string")
    match = _LINE_RE.match(line.strip())
    if match is None:
        raise ClfParseError(f"malformed log line: {line!r}")
    try:
        timestamp = datetime.strptime(match["ts"], "%d/%b/%Y:%H:%M:%S %z")
    except ValueError as exc:
        raise ClfParseError(f"invalid timestamp: {match['ts']!r}") from exc
    parts = match["request"].split(" ")
    if len(parts) != 3 or not all(parts):
        raise ClfParseError(f"invalid request: {match['request']!r}")
    method, path, protocol = parts
    if not _METHOD_RE.match(method):
        raise ClfParseError(f"invalid method: {method!r}")
    if not protocol.startswith("HTTP/"):
        raise ClfParseError(f"invalid protocol: {protocol!r}")
    status = int(match["status"])
    if not 100 <= status <= 599:
        raise ClfParseError(f"invalid status: {status}")
    size = 0 if match["size"] == "-" else int(match["size"])
    return LogRecord(
        host=match["host"],
        ident=match["ident"],
        user=match["user"],
        timestamp=timestamp,
        method=method,
        path=path,
        protocol=protocol,
        status=status,
        size=size,
    )


def parse_lines(lines: Iterable[str]) -> List[LogRecord]:
    """Parse many lines; blank lines are errors. Errors name the line number."""
    records: List[LogRecord] = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(parse_line(line))
        except ClfParseError as exc:
            raise ClfParseError(f"line {number}: {exc}") from exc
    return records
