"""Lossless conversion between seconds and concise human durations.

The canonical form lists days, hours, minutes and seconds, largest first,
separated by single spaces (``1d 2h 3m 4s``).  Zero-valued units are omitted,
except that a zero duration is written ``0s``.  Hours stay below 24 and minutes
and seconds below 60; days are unbounded.

``parse_duration`` accepts exactly the strings ``format_duration`` produces, so
the two functions are inverses of each other.
"""

from __future__ import annotations

import re

_UNIT_SECONDS = (("d", 86_400), ("h", 3_600), ("m", 60), ("s", 1))
_SECONDS_BY_UNIT = dict(_UNIT_SECONDS)
_TOKEN = re.compile(r"([0-9]+)([dhms])")


def format_duration(seconds: int) -> str:
    """Format a non-negative integer number of ``seconds``.

    Raises ``TypeError`` if ``seconds`` is not an integer (booleans are not
    accepted) and ``ValueError`` if it is negative.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError("seconds must be an integer")
    if seconds < 0:
        raise ValueError("seconds must be non-negative")

    parts: list[str] = []
    remaining = seconds
    for unit, size in _UNIT_SECONDS:
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts) or "0s"


def parse_duration(text: str) -> int:
    """Return the number of seconds described by a canonical duration string.

    Raises ``TypeError`` if ``text`` is not a string and ``ValueError`` if it is
    not in the form produced by :func:`format_duration`.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    total = 0
    for token in text.split(" "):
        match = _TOKEN.fullmatch(token)
        if match is None:
            raise ValueError("invalid duration string")
        total += int(match.group(1)) * _SECONDS_BY_UNIT[match.group(2)]

    # Re-formatting rejects repeated, unordered, zero-valued, zero-padded and
    # out-of-range units in one step.
    if format_duration(total) != text:
        raise ValueError("duration string is not in canonical form")
    return total
