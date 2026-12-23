"""Normalize RFC-3339 timestamps to canonical UTC ``Z``-suffix strings.

Pure standard library. Output format: ``YYYY-MM-DDTHH:MM:SS[.fraction]Z``.
The fraction keeps its original precision (any number of digits) with
trailing zeros removed; it is omitted when zero. Invalid input raises
``ValueError`` (leap second ``:60``, bad dates, bad offsets, wrong types,
surrounding whitespace, missing offset, results outside year 1..9999).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Iterable

__all__ = ["normalize_rfc3339", "normalize_many", "parse_rfc3339"]

_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d+))?"
    r"(?:([Zz])|([+-])(\d{2}):(\d{2}))$",
    re.ASCII,
)


def parse_rfc3339(value: str) -> tuple[datetime, str]:
    """Return ``(aware UTC datetime without fraction, fraction digits)``."""
    if not isinstance(value, str):
        raise ValueError(f"timestamp must be a string, got {type(value).__name__}")
    m = _RE.fullmatch(value)
    if m is None:
        raise ValueError(f"invalid RFC-3339 timestamp: {value!r}")
    year, month, day, hour, minute, second = (int(m.group(i)) for i in range(1, 7))
    frac = m.group(7) or ""
    if m.group(8):
        offset = timedelta(0)
    else:
        oh, om = int(m.group(10)), int(m.group(11))
        if oh > 23 or om > 59:
            raise ValueError(f"invalid UTC offset in timestamp: {value!r}")
        offset = timedelta(hours=oh, minutes=om)
        if m.group(9) == "-":
            offset = -offset
    try:
        local = datetime(year, month, day, hour, minute, second)
    except ValueError as exc:
        raise ValueError(f"invalid RFC-3339 timestamp: {value!r} ({exc})") from None
    try:
        utc = local - offset
    except OverflowError:
        raise ValueError(f"timestamp out of range after normalization: {value!r}") from None
    return utc.replace(tzinfo=timezone.utc), frac


def normalize_rfc3339(value: str) -> str:
    """Return the canonical UTC ``Z`` form of an RFC-3339 timestamp."""
    utc, frac = parse_rfc3339(value)
    out = utc.strftime("%Y-%m-%dT%H:%M:%S")
    frac = frac.rstrip("0")
    if frac:
        out += "." + frac
    return out + "Z"


def normalize_many(values: Iterable[str]) -> list[str]:
    """Normalize each value in order; the first invalid item raises ``ValueError``."""
    return [normalize_rfc3339(v) for v in values]
