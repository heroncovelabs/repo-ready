"""Format non-negative whole-second durations as concise human strings.

Pure standard library.  :func:`format_duration` turns a count of seconds into
a string such as ``"1d 2h 3m 4s"``: units are ``d`` (86400 s), ``h`` (3600 s),
``m`` (60 s) and ``s``; zero-valued units are omitted, and zero seconds render
as ``"0s"``.  :func:`parse_duration` reads such a string back into seconds.

Parsing is strict so that the round trip is lossless: the input is split on
whitespace, every token must be ``<digits><unit>``, and the units must appear
at most once each in the order ``d``, ``h``, ``m``, ``s``.  Any other input
raises :class:`ValueError` (or :class:`TypeError` for a non-string argument).
"""

from __future__ import annotations

import re

__all__ = ["UNIT_SECONDS", "format_duration", "parse_duration"]

#: Seconds per unit, largest first (the canonical output order).
UNIT_SECONDS: dict[str, int] = {"d": 86400, "h": 3600, "m": 60, "s": 1}

_TOKEN = re.compile(r"([0-9]+)([dhms])")
_UNIT_ORDER = {unit: index for index, unit in enumerate(UNIT_SECONDS)}


def format_duration(seconds: int) -> str:
    """Return ``seconds`` as a concise string such as ``"1d 2h 3m 4s"``.

    Raises :class:`TypeError` when ``seconds`` is not an ``int`` (booleans are
    rejected) and :class:`ValueError` when it is negative.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError(f"seconds must be an int, got {type(seconds).__name__}")
    if seconds < 0:
        raise ValueError(f"seconds must be non-negative, got {seconds}")
    if seconds == 0:
        return "0s"
    parts: list[str] = []
    remainder = seconds
    for unit, size in UNIT_SECONDS.items():
        value, remainder = divmod(remainder, size)
        if value:
            parts.append(f"{value}{unit}")
    return " ".join(parts)


def parse_duration(text: str) -> int:
    """Return the number of seconds described by ``text``.

    ``text`` must be non-empty, whitespace-separated tokens of the form
    ``<digits><unit>`` where ``unit`` is one of ``d``, ``h``, ``m``, ``s``.
    Units must be strictly descending (``d`` before ``h`` before ``m`` before
    ``s``) with no repeats.  Raises :class:`TypeError` for a non-string,
    and :class:`ValueError` for empty, malformed, repeated or out-of-order input.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("duration must not be empty")
    total = 0
    previous = -1
    for token in tokens:
        match = _TOKEN.fullmatch(token)
        if match is None:
            raise ValueError(f"malformed duration token: {token!r}")
        value, unit = match.groups()
        rank = _UNIT_ORDER[unit]
        if rank <= previous:
            raise ValueError(f"duration unit out of order or repeated: {token!r}")
        previous = rank
        total += int(value) * UNIT_SECONDS[unit]
    return total
