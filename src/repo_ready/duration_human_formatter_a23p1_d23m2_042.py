"""Format non-negative second counts as concise human durations and parse them back.

Canonical form: non-zero components only, in descending order of unit,
separated by single spaces, e.g. ``93784`` -> ``"1d 2h 3m 4s"``.
Zero is rendered as ``"0s"``.

Hours are 0-23, minutes and seconds are 0-59 in canonical text; days are unbounded.
``parse_duration`` accepts only this canonical form, so for every accepted string
``format_duration(parse_duration(text)) == text`` and for every valid count
``parse_duration(format_duration(n)) == n``.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["format_duration", "parse_duration"]

_UNITS: Final[tuple[tuple[str, int], ...]] = (
    ("d", 86400),
    ("h", 3600),
    ("m", 60),
    ("s", 1),
)
_LIMITS: Final[dict[str, int]] = {"h": 24, "m": 60, "s": 60}
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"(0|[1-9][0-9]*)([dhms])")


def format_duration(seconds: int) -> str:
    """Return the concise human form of a non-negative integer number of seconds.

    Raises TypeError for non-int input (bool is rejected) and ValueError for negatives.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError("seconds must be an int")
    if seconds < 0:
        raise ValueError("seconds must be non-negative")
    if seconds == 0:
        return "0s"
    parts: list[str] = []
    remaining = seconds
    for unit, size in _UNITS:
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts)


def parse_duration(text: str) -> int:
    """Parse canonical human duration text back into a number of seconds.

    Raises TypeError for non-str input, and ValueError for empty text, malformed
    tokens, units repeated or out of order, zero components (except the bare
    ``"0s"``), leading zeros, and out-of-range hours, minutes or seconds.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    tokens = text.split()
    if not tokens:
        raise ValueError("duration text is empty")
    total = 0
    last_rank = -1
    for token in tokens:
        match = _TOKEN_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid duration token: {token!r}")
        count = int(match.group(1))
        unit = match.group(2)
        rank = next(i for i, (name, _) in enumerate(_UNITS) if name == unit)
        if rank <= last_rank:
            raise ValueError("duration units must appear once each, in order d, h, m, s")
        last_rank = rank
        if count == 0 and tokens != ["0s"]:
            raise ValueError(f"zero component not allowed: {token!r}")
        if unit in _LIMITS and count >= _LIMITS[unit]:
            raise ValueError(f"component out of range: {token!r}")
        total += count * _UNITS[rank][1]
    return total
