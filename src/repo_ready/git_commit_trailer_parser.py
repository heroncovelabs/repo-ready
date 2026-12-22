"""Deterministic parser for Git commit message trailers.

``parse_commit_trailers`` reads ``Key: value`` trailers such as
``Signed-off-by`` and ``Co-authored-by`` from the final paragraph of a commit
message.  Colons anywhere earlier in the message are ignored.  The rules follow
``git interpret-trailers`` with the default ``:`` separator:

- paragraphs are separated by blank (or whitespace-only) lines, and the first
  paragraph is the subject, which never holds trailers;
- a key is ASCII letters, digits and ``-``, optionally followed by spaces or
  tabs before the colon;
- a line starting with a space or tab continues the trailer above it;
- the final paragraph is a trailer block if every line belongs to a trailer, or
  if it has a Git-generated line (``Signed-off-by:`` or
  ``(cherry picked from commit ...``) and at least a quarter of it is trailers.

Unlike Git, a line such as ``https://example.com`` is not read as a trailer.
The input is expected to be a cleaned-up message, as printed by
``git log --format=%B``: comment lines and ``---`` dividers are not stripped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TRAILER_RE = re.compile(
    r"^(?P<key>[A-Za-z0-9][A-Za-z0-9-]*)[ \t]*:(?!//)(?P<value>.*)$"
)
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_CHERRY_PICK_PREFIX = "(cherry picked from commit "
_GIT_GENERATED_PREFIXES = ("Signed-off-by: ", _CHERRY_PICK_PREFIX)
_BLANKS = " \t"


@dataclass(frozen=True)
class CommitTrailer:
    """One trailer, with the key's original spelling and an unfolded value."""

    key: str
    value: str


def parse_commit_trailers(message: str) -> tuple[CommitTrailer, ...]:
    """Return the trailers of ``message`` in the order they appear.

    Repeated keys are all kept.  Surrounding whitespace is removed from values,
    continuation lines are joined with a single space, and a value may be
    empty.  A message without a trailer block yields an empty tuple.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    contains a NUL character, which Git does not allow in commit messages.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    if "\x00" in message:
        raise ValueError("message must not contain NUL characters")

    # Each item is (key, value parts) for one trailer in the final paragraph.
    found: list[tuple[str, list[str]]] = []
    trailer_lines = 0
    other_lines = 0
    git_generated = False
    continuing = False

    for line in _final_paragraph(message):
        if line[0] in _BLANKS:
            if continuing:
                found[-1][1].append(line.strip(_BLANKS))
            else:
                other_lines += 1
            continue
        git_generated = git_generated or line.startswith(_GIT_GENERATED_PREFIXES)
        match = _TRAILER_RE.match(line)
        continuing = match is not None
        if match is not None:
            trailer_lines += 1
            found.append((match.group("key"), [match.group("value").strip(_BLANKS)]))
        elif line.startswith(_CHERRY_PICK_PREFIX):
            trailer_lines += 1
        else:
            other_lines += 1

    mostly_trailers = git_generated and trailer_lines * 3 >= other_lines
    if other_lines and not mostly_trailers:
        return ()
    return tuple(
        CommitTrailer(key, " ".join(part for part in parts if part))
        for key, parts in found
    )


def _final_paragraph(message: str) -> list[str]:
    """Return the lines of the last paragraph, or [] if it is the subject."""
    paragraphs: list[list[str]] = []
    in_paragraph = False
    for line in _NEWLINE_RE.split(message):
        if not line.strip():
            in_paragraph = False
            continue
        if not in_paragraph:
            paragraphs.append([])
            in_paragraph = True
        paragraphs[-1].append(line)
    return paragraphs[-1] if len(paragraphs) > 1 else []
