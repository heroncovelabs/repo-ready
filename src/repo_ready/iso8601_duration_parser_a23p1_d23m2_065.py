"""Parse ISO-8601 durations (PnDTnHnMnS) into exact integer seconds.

Years, months and weeks are ambiguous or out of scope and are rejected, as are
negative values, fractions, signs, empty designators and malformed input.
"""

from __future__ import annotations

import re

__all__ = ["DurationError", "parse_duration_seconds"]

_DAY = 86400
_HOUR = 3600
_MINUTE = 60

_PATTERN = re.compile(
    r"P(?:(?P<d>[0-9]+)D)?"
    r"(?:T(?:(?P<h>[0-9]+)H)?(?:(?P<m>[0-9]+)M)?(?:(?P<s>[0-9]+)S)?)?",
    re.ASCII,
)


class DurationError(ValueError):
    """Raised when a duration string is invalid or ambiguous."""


def parse_duration_seconds(text: str) -> int:
    """Return the total number of seconds in an ISO-8601 duration."""
    if not isinstance(text, str):
        raise DurationError("duration must be a string")
    if not text:
        raise DurationError("duration is empty")
    if "-" in text:
        raise DurationError(f"negative components are not allowed: {text!r}")
    match = _PATTERN.fullmatch(text)
    if match is None:
        raise DurationError(f"invalid or ambiguous duration: {text!r}")
    if text == "P" or text.endswith("T"):
        raise DurationError(f"duration has no components: {text!r}")
    d, h, m, s = (match.group(k) for k in ("d", "h", "m", "s"))
    return (
        int(d or 0) * _DAY
        + int(h or 0) * _HOUR
        + int(m or 0) * _MINUTE
        + int(s or 0)
    )
