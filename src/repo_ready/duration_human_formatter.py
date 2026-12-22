"""Human-readable formatting and lossless parsing of durations in seconds.

``format_duration`` renders a non-negative integer number of seconds as a
compact string made of day, hour, minute and second components, for example
``93784`` becomes ``"1d 2h 3m 4s"``.  Components that are zero are omitted, so
``3600`` becomes ``"1h"`` and ``0`` becomes ``"0s"``.

``parse_duration`` is the exact inverse.  It accepts only the canonical form
produced by ``format_duration``: components appear in descending unit order,
each unit at most once, every count is written without leading zeros, and
components are separated by single spaces with no surrounding whitespace.
Because of that restriction the mapping is one-to-one, so
``parse_duration(format_duration(n)) == n`` for every ``n`` and
``format_duration(parse_duration(s)) == s`` for every accepted ``s``.

Invalid input raises ``TypeError`` (wrong type, including ``bool``) or
``ValueError`` (negative, malformed or non-canonical text).  Error messages
never echo the offending input.
"""

from __future__ import annotations

import re

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR

#: Unit suffixes in descending order of magnitude, with their size in seconds.
UNITS: tuple[tuple[str, int], ...] = (
    ("d", SECONDS_PER_DAY),
    ("h", SECONDS_PER_HOUR),
    ("m", SECONDS_PER_MINUTE),
    ("s", 1),
)

_UNIT_SECONDS: dict[str, int] = dict(UNITS)
_TOKEN_RE = re.compile(r"(0|[1-9][0-9]*)([dhms])")


def format_duration(seconds: int) -> str:
    """Return the canonical human string for a non-negative whole number of seconds.

    Raises ``TypeError`` if ``seconds`` is not an ``int`` (``bool`` is rejected)
    and ``ValueError`` if it is negative.
    """
    if type(seconds) is not int:
        raise TypeError("duration must be an int number of seconds")
    if seconds < 0:
        raise ValueError("duration must be non-negative")

    if seconds == 0:
        return "0s"

    parts: list[str] = []
    remainder = seconds
    for suffix, size in UNITS:
        count, remainder = divmod(remainder, size)
        if count:
            parts.append(f"{count}{suffix}")
    return " ".join(parts)


def parse_duration(text: str) -> int:
    """Return the number of seconds encoded by a canonical human duration string.

    Raises ``TypeError`` if ``text`` is not a ``str``, and ``ValueError`` if it
    is empty or is not exactly in the form produced by ``format_duration``.
    """
    if type(text) is not str:
        raise TypeError("duration text must be a str")
    if not text:
        raise ValueError("duration text must not be empty")

    tokens = text.split(" ")
    if len(tokens) == 1 and tokens[0] == "0s":
        return 0

    total = 0
    previous_rank = -1
    for token in tokens:
        match = _TOKEN_RE.fullmatch(token)
        if match is None:
            raise ValueError("malformed duration text")
        count_text, suffix = match.groups()
        rank = _unit_rank(suffix)
        if rank <= previous_rank:
            raise ValueError("duration units must be unique and in descending order")
        if count_text == "0":
            raise ValueError("zero-valued components must be omitted")
        previous_rank = rank
        total += int(count_text) * _UNIT_SECONDS[suffix]
    return total


def _unit_rank(suffix: str) -> int:
    for index, (unit, _size) in enumerate(UNITS):
        if unit == suffix:
            return index
    raise ValueError("unknown duration unit")
