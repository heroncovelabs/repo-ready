"""Parse git commit message trailers such as ``Signed-off-by`` lines.

Trailers are ``Token: value`` lines in the *final paragraph* of a commit
message, as written by ``git commit --signoff`` or ``git interpret-trailers``::

    Fix the frobnicator

    The widget broke when: the input was empty.

    Signed-off-by: Ada Lovelace <ada@example.com>
    Co-authored-by: Alan Turing <alan@example.com>

The rules applied here are deliberately strict and deterministic:

- line endings are normalised (``\\r\\n`` and ``\\r`` become ``\\n``);
- paragraphs are separated by blank (whitespace-only) lines;
- only the last paragraph is considered, and never the first one, so a
  subject line such as ``fix: typo`` is not mistaken for a trailer;
- every line of that paragraph must be either a trailer (a token of ASCII
  letters, digits and hyphens, immediately followed by ``:``) or a
  continuation line starting with whitespace that extends the previous
  trailer's value; otherwise the paragraph is ordinary body text and no
  trailers are returned.

Colons in the body ("broke when: the input was empty") are therefore ignored.
Trailers are returned in message order, keys keep their original spelling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Trailer", "get_trailer_values", "parse_trailers"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_TRAILER_RE = re.compile(r"^(?P<key>[A-Za-z0-9][A-Za-z0-9-]*):(?P<value>.*)$")


@dataclass(frozen=True)
class Trailer:
    """A single ``key: value`` trailer from a commit message."""

    key: str
    value: str


def _split_paragraphs(message: str) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in message.split("\n"):
        if line.strip():
            current.append(line.rstrip())
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)
    return paragraphs


def _parse_block(lines: list[str]) -> list[Trailer] | None:
    """Return the trailers in ``lines``, or ``None`` if it is not a trailer block."""
    entries: list[tuple[str, list[str]]] = []
    for line in lines:
        if line[0] in " \t":
            if not entries:
                return None
            entries[-1][1].append(line.strip())
            continue
        match = _TRAILER_RE.match(line)
        if match is None:
            return None
        entries.append((match.group("key"), [match.group("value").strip()]))
    return [
        Trailer(key, " ".join(part for part in parts if part))
        for key, parts in entries
    ]


def parse_trailers(message: str) -> list[Trailer]:
    """Parse the trailers from the final paragraph of a commit ``message``.

    Returns an empty list when the message has no trailer block.

    Raises:
        TypeError: if ``message`` is not a ``str``.
    """
    if not isinstance(message, str):
        raise TypeError(f"message must be a str, got {type(message).__name__}")
    normalised = message.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = _split_paragraphs(normalised)
    if len(paragraphs) < 2:
        return []
    return _parse_block(paragraphs[-1]) or []


def get_trailer_values(trailers: list[Trailer], key: str) -> list[str]:
    """Return the values of every trailer named ``key``, case-insensitively.

    Raises:
        TypeError: if ``key`` is not a ``str`` or ``trailers`` holds a
            non-:class:`Trailer` item.
        ValueError: if ``key`` is not a valid trailer token.
    """
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not _TOKEN_RE.fullmatch(key):
        raise ValueError(f"invalid trailer key: {key!r}")
    wanted = key.lower()
    values: list[str] = []
    for trailer in trailers:
        if not isinstance(trailer, Trailer):
            raise TypeError(
                f"trailers must contain Trailer items, got {type(trailer).__name__}"
            )
        if trailer.key.lower() == wanted:
            values.append(trailer.value)
    return values
