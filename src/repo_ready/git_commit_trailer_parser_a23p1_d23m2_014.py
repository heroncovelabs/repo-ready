"""Parse git commit message trailers such as ``Signed-off-by`` and ``Co-authored-by``.

Trailers are only recognised in the final paragraph of a commit message, and only
when that paragraph is not the subject line and every line in it is either a
``Key: value`` trailer or an indented continuation of the previous trailer.
Colons that appear in the subject or body are therefore never mistaken for
trailers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Trailer", "get_trailer_values", "parse_trailers"]

_KEY_PATTERN = r"[A-Za-z0-9][A-Za-z0-9-]*"
_KEY_RE = re.compile(_KEY_PATTERN)
_TRAILER_LINE_RE = re.compile(rf"^(?P<key>{_KEY_PATTERN}):(?P<value>.*)$")


@dataclass(frozen=True)
class Trailer:
    """A single ``key: value`` trailer from a commit message."""

    key: str
    value: str


def _paragraphs(message: str) -> list[list[str]]:
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in message.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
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
    keys: list[str] = []
    values: list[list[str]] = []
    for line in lines:
        if line[0] in " \t":
            if not keys:
                return None
            values[-1].append(line.strip())
            continue
        match = _TRAILER_LINE_RE.match(line)
        if match is None:
            return None
        keys.append(match.group("key"))
        values.append([match.group("value").strip()])
    return [
        Trailer(key=key, value=" ".join(part for part in parts if part))
        for key, parts in zip(keys, values)
    ]


def parse_trailers(message: str) -> list[Trailer]:
    """Return the trailers of ``message`` in the order they appear.

    Returns an empty list when the message has no trailer block. Raises
    ``TypeError`` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError(f"message must be a str, got {type(message).__name__}")
    paragraphs = _paragraphs(message)
    if len(paragraphs) < 2:
        return []
    return _parse_block(paragraphs[-1]) or []


def get_trailer_values(message: str, key: str) -> list[str]:
    """Return the values of every trailer named ``key`` (case-insensitive).

    Raises ``TypeError`` for non-string arguments and ``ValueError`` if ``key``
    is not a valid trailer key.
    """
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"invalid trailer key: {key!r}")
    wanted = key.lower()
    return [t.value for t in parse_trailers(message) if t.key.lower() == wanted]
