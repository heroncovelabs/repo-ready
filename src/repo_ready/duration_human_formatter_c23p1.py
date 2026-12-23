"""Format non-negative whole-second durations as short human strings.

Pure standard library.  :func:`format_duration` turns a non-negative integer
number of seconds into a string such as ``"1d 2h 3m 4s"``:

- units are days (``d``), hours (``h``), minutes (``m``) and seconds (``s``),
  always in that order, separated by single spaces;
- zero-valued units are omitted, so ``3600`` becomes ``"1h"``;
- zero seconds becomes ``"0s"``;
- days are not split into weeks or months, so ``604800`` becomes ``"7d"``.

:func:`parse_duration` is the exact inverse: for every non-negative ``int``
``n``, ``parse_duration(format_duration(n)) == n``.  It accepts the same
canonical form, tolerating surrounding whitespace and extra spaces between
tokens.  Each unit may appear at most once and must follow the order
``d``, ``h``, ``m``, ``s``.

Invalid input raises :class:`ValueError` (or :class:`TypeError` for values of
the wrong Python type).
"""

from __future__ import annotations

import re

__all__ = [
    "SECONDS_PER_UNIT",
    "UNIT_ORDER",
    "format_duration",
    "parse_duration",
]

#: Seconds in each unit, keyed by its suffix letter.
SECONDS_PER_UNIT = {"d": 86400, "h": 3600, "m": 60, "s": 1}

#: Units from largest to smallest; output and accepted input follow this order.
UNIT_ORDER = ("d", "h", "m", "s")

_TOKEN_RE = re.compile(r"([0-9]+)([dhms])")


def format_duration(seconds: int) -> str:
    """Return the concise human form of ``seconds``.

    Raises :class:`TypeError` if ``seconds`` is not an ``int`` (booleans are
    rejected) and :class:`ValueError` if it is negative.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError(f"seconds must be an int, got {type(seconds).__name__}")
    if seconds < 0:
        raise ValueError(f"seconds must be non-negative, got {seconds}")
    if seconds == 0:
        return "0s"

    parts: list[str] = []
    remainder = seconds
    for unit in UNIT_ORDER:
        amount, remainder = divmod(remainder, SECONDS_PER_UNIT[unit])
        if amount:
            parts.append(f"{amount}{unit}")
    return " ".join(parts)


def parse_duration(text: str) -> int:
    """Return the number of seconds described by ``text``.

    ``text`` must be a non-empty string of ``<digits><unit>`` tokens separated
    by whitespace, with units ``d``, ``h``, ``m``, ``s`` each used at most once
    and in that order.  Raises :class:`TypeError` for non-string input and
    :class:`ValueError` for empty or malformed input.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("duration must not be empty")

    total = 0
    previous_rank = -1
    for token in tokens:
        match = _TOKEN_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid duration token: {token!r}")
        amount, unit = int(match.group(1)), match.group(2)
        rank = UNIT_ORDER.index(unit)
        if rank <= previous_rank:
            raise ValueError(f"duration unit out of order or repeated: {token!r}")
        previous_rank = rank
        total += amount * SECONDS_PER_UNIT[unit]
    return total
