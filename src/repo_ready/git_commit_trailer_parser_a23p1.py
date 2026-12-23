"""Parse git commit message trailers from the final paragraph.

Pure standard library. Only the last paragraph of the message (after the
subject/body) is considered, and only when every line of it is a trailer
(``Key: value``) or an indented continuation of the previous trailer.
Colons in the subject or body are therefore ignored.
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = ["Trailer", "parse_trailers", "get_trailer_values"]

_TRAILER_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9-]*)[ \t]*:[ \t]*(.*)$")


class Trailer(NamedTuple):
    key: str
    value: str


def parse_trailers(message: str) -> list[Trailer]:
    """Return trailers of the final paragraph in order, or ``[]`` if none.

    Raises ``TypeError`` for non-string input. Lines starting with ``#`` are
    treated as comments and skipped. A message consisting of a single
    paragraph (subject only) has no trailers.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    lines = [
        line.rstrip()
        for line in message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if not line.startswith("#")
    ]
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        return []
    start = len(lines)
    while start > 0 and lines[start - 1]:
        start -= 1
    if start == 0:
        # Only one paragraph: it is the subject, never trailers.
        return []
    result: list[Trailer] = []
    for line in lines[start:]:
        if line[0] in " \t":
            if not result:
                return []
            cont = line.strip()
            prev = result[-1]
            result[-1] = Trailer(prev.key, (prev.value + "\n" + cont) if prev.value else cont)
            continue
        match = _TRAILER_RE.match(line)
        if match is None:
            return []
        result.append(Trailer(match.group(1), match.group(2).strip()))
    return result


def get_trailer_values(message: str, key: str) -> list[str]:
    """Return values of trailers whose key equals ``key`` (case-insensitive)."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError("key must be a non-empty string")
    wanted = key.strip().lower()
    return [t.value for t in parse_trailers(message) if t.key.lower() == wanted]
