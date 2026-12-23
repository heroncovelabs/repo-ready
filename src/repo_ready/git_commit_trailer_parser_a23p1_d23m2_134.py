"""Parse git commit message trailers such as ``Signed-off-by`` or ``Co-authored-by``.

Git treats only the final paragraph of a commit message as a trailer block.
Colons in earlier paragraphs (the subject or the body) are ignored, and the
first paragraph is never a trailer block, so a single-paragraph message has no
trailers.

Within the trailer block every line must be either a ``Key: value`` trailer or
an indented continuation line that extends the value of the preceding trailer.
Any other line makes the final paragraph ordinary prose, so the message has no
trailers.  Lines beginning with ``#`` are git comments and are dropped before
parsing.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_TRAILER_RE = re.compile(r"^(?P<key>[A-Za-z][A-Za-z0-9-]*)\s*:\s*(?P<value>.*)$")


@dataclass(frozen=True)
class Trailer:
    """One ``key: value`` trailer.

    ``key`` is kept exactly as written in the message; ``value`` has its
    surrounding whitespace removed and any continuation lines joined with a
    single space.
    """

    key: str
    value: str


def _paragraphs(lines: Iterable[str]) -> list[list[str]]:
    """Split lines into paragraphs separated by whitespace-only lines."""
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)
    return paragraphs


def parse_trailers(message: str) -> tuple[Trailer, ...]:
    """Return the trailers found in the final paragraph of a commit message.

    Returns an empty tuple when the message has fewer than two paragraphs, when
    the final paragraph contains a line that is neither a trailer nor an
    indented continuation, or when the final paragraph begins with a
    continuation line.  Trailers are returned in message order.

    Raises:
        TypeError: if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")

    lines = [line for line in message.splitlines() if not line.startswith("#")]
    paragraphs = _paragraphs(lines)
    if len(paragraphs) < 2:
        return ()

    trailers: list[Trailer] = []
    for line in paragraphs[-1]:
        if line[0] in " \t":
            if not trailers:
                return ()
            previous = trailers[-1]
            joined = f"{previous.value} {line.strip()}".strip()
            trailers[-1] = Trailer(key=previous.key, value=joined)
            continue
        match = _TRAILER_RE.match(line)
        if match is None:
            return ()
        trailers.append(Trailer(key=match.group("key"), value=match.group("value").strip()))
    return tuple(trailers)
