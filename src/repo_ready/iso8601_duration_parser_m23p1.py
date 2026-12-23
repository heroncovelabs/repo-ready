"""Parse ISO-8601 ``PnDTnHnMnS`` durations into exact integer seconds.

Only components with a fixed length are accepted: days (86400 seconds), hours,
minutes and seconds.  Each is optional, but at least one must be present, they
must appear in that order, and the ``T`` designator must introduce at least one
time component.  Values are unsigned ASCII integers and are not range limited,
so ``PT90M`` is 5400 seconds.

Everything else is rejected, including signs, fractions, lowercase
designators, surrounding whitespace, and the year, month and week designators
(a month before ``T`` has no fixed length).
"""

from __future__ import annotations

import re

_SECONDS_PER_DAY = 86_400
_SECONDS_PER_HOUR = 3_600
_SECONDS_PER_MINUTE = 60

_DURATION_RE = re.compile(
    r"P(?:(?P<days>[0-9]+)D)?"
    r"(?:T(?:(?P<hours>[0-9]+)H)?"
    r"(?:(?P<minutes>[0-9]+)M)?"
    r"(?:(?P<seconds>[0-9]+)S)?)?"
)


class DurationParseError(ValueError):
    """Raised when a string is not a supported ISO-8601 duration."""


def parse_duration(text: str) -> int:
    """Return the length of the duration *text* in whole seconds.

    Raises :class:`TypeError` if *text* is not a string and
    :class:`DurationParseError` if it is not a valid ``PnDTnHnMnS`` duration
    or a component has more digits than the interpreter can convert.
    """
    if not isinstance(text, str):
        raise TypeError(f"duration must be a str, not {type(text).__name__}")

    match = _DURATION_RE.fullmatch(text)
    # A bare "P" and a "T" with nothing after it both satisfy the pattern.
    if match is None or text == "P" or text.endswith("T"):
        raise DurationParseError(f"invalid PnDTnHnMnS duration: {text!r}")

    try:
        days, hours, minutes, seconds = (
            int(value) for value in match.groups(default="0")
        )
    except ValueError as exc:
        raise DurationParseError("duration component has too many digits") from exc

    return (
        days * _SECONDS_PER_DAY
        + hours * _SECONDS_PER_HOUR
        + minutes * _SECONDS_PER_MINUTE
        + seconds
    )
