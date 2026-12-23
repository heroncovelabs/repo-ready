"""Parse RFC 3339 timestamps and normalize them to canonical UTC (Z suffix)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

__all__ = ["Rfc3339Error", "parse_rfc3339", "normalize_rfc3339", "normalize_many"]


class Rfc3339Error(ValueError):
    """Raised when a value is not a valid RFC 3339 timestamp."""


_PATTERN = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[Tt]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<frac>\d+))?"
    r"(?:(?P<zulu>[Zz])|(?P<sign>[+-])(?P<oh>\d{2}):(?P<om>\d{2}))",
    re.ASCII,
)


def parse_rfc3339(text: str) -> datetime:
    """Parse ``text`` into an aware datetime in UTC.

    Raises Rfc3339Error for non-strings, malformed text, out-of-range fields,
    leap seconds, sub-microsecond precision that would be lost, or results
    outside the representable range.
    """
    if not isinstance(text, str):
        raise Rfc3339Error(f"timestamp must be a string, got {type(text).__name__}")
    match = _PATTERN.fullmatch(text)
    if match is None:
        raise Rfc3339Error(f"invalid RFC 3339 timestamp: {text!r}")
    frac = match.group("frac") or ""
    if len(frac) > 6:
        if frac[6:].strip("0"):
            raise Rfc3339Error(f"sub-microsecond precision not supported: {text!r}")
        frac = frac[:6]
    micro = int(frac.ljust(6, "0")) if frac else 0
    try:
        local = datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            micro,
        )
    except ValueError as exc:
        raise Rfc3339Error(f"invalid date/time in {text!r}: {exc}") from exc
    offset = timedelta()
    if match.group("zulu") is None:
        oh, om = int(match.group("oh")), int(match.group("om"))
        if oh > 23 or om > 59:
            raise Rfc3339Error(f"invalid UTC offset in {text!r}")
        offset = timedelta(hours=oh, minutes=om)
        if match.group("sign") == "-":
            offset = -offset
    try:
        return (local - offset).replace(tzinfo=timezone.utc)
    except OverflowError as exc:
        raise Rfc3339Error(f"timestamp out of range after UTC conversion: {text!r}") from exc


def normalize_rfc3339(text: str) -> str:
    """Return the canonical UTC form ``YYYY-MM-DDTHH:MM:SS[.f]Z``.

    Fractional seconds are omitted when zero, otherwise trailing zeros are trimmed.
    """
    moment = parse_rfc3339(text)
    base = moment.strftime("%Y-%m-%dT%H:%M:%S")
    if moment.microsecond:
        base += "." + f"{moment.microsecond:06d}".rstrip("0")
    return base + "Z"


def normalize_many(values: list[str]) -> list[str]:
    """Normalize each value in order; the first invalid one raises Rfc3339Error."""
    return [normalize_rfc3339(v) for v in values]
