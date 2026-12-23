"""Format non-negative integer second durations as human strings and parse them back.

Examples::

    format_duration(93784)     -> "1d 2h 3m 4s"
    format_duration(3600)      -> "1h"
    format_duration(0)         -> "0s"
    parse_duration("1d 2h 3m 4s") -> 93784

Only the units ``d``, ``h``, ``m`` and ``s`` are used.  Zero-valued units are
omitted when formatting.  Parsing accepts whitespace-separated tokens of the
form ``<digits><unit>``; each unit may appear at most once and tokens may be
in any order.  Invalid input raises ``TypeError`` or ``ValueError``; input
values are never echoed into error messages.
"""

from __future__ import annotations

import re

SECONDS_PER_UNIT: dict[str, int] = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_UNIT_ORDER: tuple[str, ...] = ("d", "h", "m", "s")
_TOKEN_RE = re.compile(r"^([0-9]+)([dhms])$")


def format_duration(seconds: int) -> str:
    """Return a concise human string for a non-negative whole number of seconds.

    Raises ``TypeError`` if ``seconds`` is not an ``int`` (booleans rejected)
    and ``ValueError`` if it is negative.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError("seconds must be an int")
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    if seconds == 0:
        return "0s"

    parts: list[str] = []
    remainder = seconds
    for unit in _UNIT_ORDER:
        size = SECONDS_PER_UNIT[unit]
        count, remainder = divmod(remainder, size)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts)


def parse_duration(text: str) -> int:
    """Parse a human duration string produced by :func:`format_duration`.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` if it
    is empty, contains a malformed token, an unknown unit, or repeats a unit.
    """
    if not isinstance(text, str):
        raise TypeError("duration text must be a str")
    tokens = text.split()
    if not tokens:
        raise ValueError("duration text must not be empty")

    seen: set[str] = set()
    total = 0
    for token in tokens:
        match = _TOKEN_RE.match(token)
        if match is None:
            raise ValueError("invalid duration token")
        count_text, unit = match.groups()
        if unit in seen:
            raise ValueError("duplicate duration unit")
        seen.add(unit)
        total += int(count_text) * SECONDS_PER_UNIT[unit]
    return total
