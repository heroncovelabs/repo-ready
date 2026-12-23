"""Parse Apache Common Log Format (CLF) lines into typed records.

The accepted layout is ``%h %l %u %t "%r" %>s %b``::

    host ident authuser [10/Oct/2000:13:55:36 -0700] "GET /a HTTP/1.0" 200 2326

The ``ident`` and ``authuser`` fields are required but not retained.  Month
names are matched against a fixed English table, so parsing does not depend on
the process locale.  Error messages never include log content, so hosts, paths
and user names do not leak into diagnostics.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_MONTHS = {
    name: number
    for number, name in enumerate(
        "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), start=1
    )
}

_LINE_RE = re.compile(
    r"(?P<host>\S+) \S+ \S+ "
    r"\[(?P<day>[0-9]{2})/(?P<month>[A-Za-z]{3})/(?P<year>[0-9]{4})"
    r":(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r" (?P<sign>[+-])(?P<offset_hours>[0-9]{2})(?P<offset_minutes>[0-9]{2})\] "
    # Apache backslash-escapes quotes and backslashes inside the request line.
    r'"(?P<method>[!#$%&\'*+.^_`|~0-9A-Za-z-]+)'
    r' (?P<path>(?:\\\S|[^\s"\\])+)'
    r'(?: HTTP/[0-9](?:\.[0-9])?)?" '
    r"(?P<status>[1-5][0-9]{2}) "
    r"(?P<size>-|[0-9]{1,19})"
)


@dataclass(frozen=True)
class ClfRecord:
    """One parsed access log entry.

    ``timestamp`` is timezone-aware and keeps the offset written in the log.
    ``path`` is the request target exactly as logged, including any query
    string; percent-encoding and Apache backslash escapes are not decoded.
    ``size`` is the response body size in bytes, with ``-`` read as ``0``.
    """

    host: str
    timestamp: datetime
    method: str
    path: str
    status: int
    size: int


def _timestamp(match: re.Match[str]) -> datetime:
    """Build an aware datetime from a matched line, or raise ``ValueError``."""
    month = _MONTHS.get(match["month"])
    offset_minutes = int(match["offset_minutes"])
    if month is None or offset_minutes > 59:
        raise ValueError("invalid timestamp")
    offset = timedelta(hours=int(match["offset_hours"]), minutes=offset_minutes)
    if match["sign"] == "-":
        offset = -offset
    return datetime(
        int(match["year"]),
        month,
        int(match["day"]),
        int(match["hour"]),
        int(match["minute"]),
        int(match["second"]),
        tzinfo=timezone(offset),  # rejects offsets of 24 hours or more
    )


def parse_clf_line(line: str) -> ClfRecord:
    """Parse a single CLF line into a :class:`ClfRecord`.

    One trailing ``\\n`` or ``\\r\\n`` is ignored.  The request line must hold
    a method and a target; the ``HTTP/x.y`` protocol is optional (HTTP/0.9).
    Extra trailing fields, such as those of the Combined Log Format, are
    rejected.

    Raises:
        TypeError: if ``line`` is not a string.
        ValueError: if the line is not valid CLF, including a request logged
            as ``"-"`` or a timestamp that is not a real date and time.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    if line.endswith("\n"):
        line = line[:-1].removesuffix("\r")
    match = _LINE_RE.fullmatch(line)
    if match is None:
        raise ValueError("not a Common Log Format line")
    try:
        timestamp = _timestamp(match)
    except ValueError:
        raise ValueError("invalid timestamp") from None
    size = match["size"]
    return ClfRecord(
        host=match["host"],
        timestamp=timestamp,
        method=match["method"],
        path=match["path"],
        status=int(match["status"]),
        size=0 if size == "-" else int(size),
    )


def parse_clf_lines(lines: Iterable[str]) -> tuple[ClfRecord, ...]:
    """Parse many CLF lines, such as an open text file, in input order.

    Blank lines are skipped.  Parsing is all-or-nothing: the first invalid
    line raises.

    Raises:
        TypeError: if ``lines`` is itself a string or bytes, or an item is not
            a string.
        ValueError: for an invalid line, prefixed with its 1-based number.
    """
    if isinstance(lines, (str, bytes)):
        raise TypeError("lines must be an iterable of str, not a single string")
    records: list[ClfRecord] = []
    for number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        try:
            records.append(parse_clf_line(line))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
    return tuple(records)
