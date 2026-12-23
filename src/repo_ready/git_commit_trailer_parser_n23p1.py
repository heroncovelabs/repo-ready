"""Parse git commit message trailers from the final paragraph of a message.

Trailers such as ``Signed-off-by:`` or ``Co-authored-by:`` are only read from
the last paragraph of a commit message, the block of lines after the final
blank line.  Colons in earlier body paragraphs are ignored, so prose such as
``Note: this changes the API`` never becomes a trailer.

The rules follow git's trailer convention:

* The first paragraph is the subject line and never holds trailers, so a
  message with a single paragraph has no trailers.
* Every line of the final paragraph must be either a ``Token: value`` trailer
  or a continuation line that starts with a space or tab.  Any other line
  (prose, or a continuation before the first trailer) means the final
  paragraph is not a trailer block, and the result is empty.
* A continuation line is appended to the preceding trailer's value, joined
  with a single space.
* Tokens are an ASCII letter or digit followed by letters, digits or hyphens.
  Token matching is case-sensitive and the original spelling is preserved.
* Line endings may be ``\\n``, ``\\r\\n`` or ``\\r``.

The parser is pure: it never performs I/O and its output depends only on the
input text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TRAILER_RE = re.compile(r"\A([A-Za-z0-9][A-Za-z0-9-]*):[ \t]*(.*)\Z")


@dataclass(frozen=True)
class Trailer:
    """One ``token: value`` trailer.

    ``token`` is the trailer name as written (for example ``Signed-off-by``)
    and ``value`` is the text after the colon with surrounding whitespace
    removed; continuation lines are folded into it.
    """

    token: str
    value: str


def _paragraphs(lines: list[str]) -> list[list[str]]:
    """Split lines into non-empty paragraphs separated by blank lines."""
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


def _parse_block(block: list[str]) -> tuple[Trailer, ...]:
    """Return the trailers of a final paragraph, or ``()`` if it is not a block."""
    tokens: list[str] = []
    values: list[list[str]] = []
    for line in block:
        if line[0] in " \t":
            if not values:
                return ()
            values[-1].append(line.strip())
            continue
        match = _TRAILER_RE.match(line.rstrip())
        if match is None:
            return ()
        tokens.append(match.group(1))
        values.append([match.group(2).strip()])
    return tuple(
        Trailer(token=token, value=" ".join(part for part in parts if part))
        for token, parts in zip(tokens, values)
    )


def parse_trailers(message: str) -> tuple[Trailer, ...]:
    """Return the trailers found in the final paragraph of ``message``.

    Trailers in earlier paragraphs (including the subject) are ignored, as are
    colons in body text.  If the final paragraph contains a line that is
    neither a trailer nor a continuation of one, the paragraph is not a
    trailer block and an empty tuple is returned.  A message with only one
    paragraph, or an empty or whitespace-only message, has no trailers.

    Raises:
        TypeError: if ``message`` is not a string.
        ValueError: if ``message`` contains a NUL character.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if "\x00" in message:
        raise ValueError("message must not contain NUL characters")

    normalized = message.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = _paragraphs(normalized.split("\n"))
    if len(paragraphs) < 2:
        return ()
    return _parse_block(paragraphs[-1])
