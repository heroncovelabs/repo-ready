"""Parse ISO-8601 durations of the form ``PnDTnHnMnS`` into exact integer seconds.

Only day, hour, minute and second components are accepted. Year and month
components are rejected because their length in seconds is ambiguous (it
depends on the calendar), and week components are outside the supported
``PnDTnHnMnS`` grammar. Negative, signed, fractional and otherwise malformed
components are rejected with :class:`DurationParseError`.
"""

from __future__ import annotations

import re

__all__ = ["DurationParseError", "parse_duration"]

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR

# ``[0-9]`` rather than ``\d`` so non-ASCII digits are not accepted.
_DURATION_RE = re.compile(
    r"P"
    r"(?:(?P<days>[0-9]+)D)?"
    r"(?:T"
    r"(?:(?P<hours>[0-9]+)H)?"
    r"(?:(?P<minutes>[0-9]+)M)?"
    r"(?:(?P<seconds>[0-9]+)S)?"
    r")?"
)

_UNIT_SECONDS = (
    ("days", SECONDS_PER_DAY),
    ("hours", SECONDS_PER_HOUR),
    ("minutes", SECONDS_PER_MINUTE),
    ("seconds", 1),
)


class DurationParseError(ValueError):
    """Raised when a string is not a supported ISO-8601 duration."""


def _diagnose(text: str) -> str:
    """Return a human-readable reason why ``text`` failed to parse."""
    if not text:
        return "duration is empty"
    if text != text.strip():
        return "duration must not contain surrounding whitespace"
    if text[0] in "+-":
        return "signed durations are not supported"
    if "-" in text:
        return "negative components are not supported"
    if "." in text or "," in text:
        return "fractional components are not supported"
    if not text.startswith("P"):
        return "duration must start with 'P'"
    date_part = text[1:].split("T", 1)[0]
    if "Y" in date_part or "M" in date_part:
        return "year and month components are ambiguous and not supported"
    if "W" in date_part:
        return "week components are not supported"
    return "duration is malformed"


def parse_duration(text: str) -> int:
    """Return the total number of seconds represented by ``text``.

    ``text`` must match ``P[nD][T[nH][nM][nS]]`` with at least one component,
    components in that order, non-negative integer values and an upper-case
    designator for each. A ``T`` must be followed by at least one time
    component.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        DurationParseError: if ``text`` is not a supported duration.
    """
    if not isinstance(text, str):
        raise TypeError(f"duration must be a str, not {type(text).__name__}")

    match = _DURATION_RE.fullmatch(text)
    if match is None:
        raise DurationParseError(f"{_diagnose(text)}: {text!r}")

    values = match.groupdict()
    if all(value is None for value in values.values()):
        raise DurationParseError(f"duration has no components: {text!r}")
    if text.endswith("T"):
        raise DurationParseError(f"'T' must be followed by a time component: {text!r}")

    return sum(
        int(values[name]) * factor
        for name, factor in _UNIT_SECONDS
        if values[name] is not None
    )
