"""Deterministic parser for git commit message trailers.

Trailers such as ``Signed-off-by`` and ``Co-authored-by`` are read only from
the final paragraph of a commit message, so colons in the subject or body are
never mistaken for trailers.  The rules are a strict subset of those used by
``git interpret-trailers``:

- the first paragraph is the subject and never holds trailers;
- every line of the final paragraph must be a ``Token: value`` trailer, an
  indented continuation of the trailer above it, or a
  ``(cherry picked from commit ...)`` note, otherwise the paragraph is prose;
- a token consists of ASCII letters, digits and hyphens, optionally followed
  by spaces or tabs before the colon;
- a colon directly followed by ``//`` is a URL, not a trailer separator.

Continuation lines are unfolded into the value, joined by single spaces.
Trailers are returned in message order and repeated keys are preserved.
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = ["Trailer", "parse_trailers", "trailer_values"]

_TRAILER_RE = re.compile(
    r"^(?P<key>[A-Za-z0-9][A-Za-z0-9-]*)[ \t]*:(?!//)(?P<value>.*)$"
)
_CHERRY_PICK_RE = re.compile(r"^\(cherry picked from commit [0-9a-fA-F]+\)[ \t]*$")


class Trailer(NamedTuple):
    """One trailer, with the key spelled as it appears in the message."""

    key: str
    value: str


def parse_trailers(message: str) -> list[Trailer]:
    """Return the trailers in the final paragraph of ``message``.

    Returns an empty list when there is no trailer paragraph.  Raises
    :class:`TypeError` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")

    trailers: list[tuple[str, list[str]]] = []
    can_continue = False
    for line in _final_paragraph(message):
        if line[0] in " \t":
            if not can_continue:
                return []
            trailers[-1][1].append(line.strip())
            continue
        if _CHERRY_PICK_RE.match(line):
            can_continue = False
            continue
        match = _TRAILER_RE.match(line)
        if match is None:
            return []
        trailers.append((match.group("key"), [match.group("value").strip()]))
        can_continue = True

    return [
        Trailer(key, " ".join(part for part in parts if part))
        for key, parts in trailers
    ]


def trailer_values(message: str, key: str) -> list[str]:
    """Return the values of every ``key`` trailer, matching case-insensitively."""
    wanted = key.lower()
    return [
        trailer.value
        for trailer in parse_trailers(message)
        if trailer.key.lower() == wanted
    ]


def _final_paragraph(message: str) -> list[str]:
    """Return the lines of the last paragraph, or ``[]`` if it is the subject."""
    text = message.removeprefix("\ufeff").replace("\r\n", "\n")
    paragraphs: list[list[str]] = []
    in_paragraph = False
    for line in text.split("\n"):
        if not line.strip():
            in_paragraph = False
            continue
        if not in_paragraph:
            paragraphs.append([])
            in_paragraph = True
        paragraphs[-1].append(line)
    return paragraphs[-1] if len(paragraphs) > 1 else []
