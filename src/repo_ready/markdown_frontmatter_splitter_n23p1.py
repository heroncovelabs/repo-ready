"""Split YAML frontmatter delimited by ``---`` fences from Markdown text.

Pure standard library.  :func:`split_frontmatter` returns a
:class:`FrontmatterSplit` whose ``status`` distinguishes three cases:

- ``present``: the text opens with a ``---`` fence line and a later
  ``---`` fence line closes it.  ``frontmatter`` holds the exact text between
  the fences (line endings included, empty when the block is empty) and
  ``body`` holds everything after the closing fence line.
- ``missing``: the first line is not a ``---`` fence (or the text is empty).
  There is no frontmatter; ``body`` is the whole text.
- ``unclosed``: the text opens with a ``---`` fence but no closing fence
  follows.  There is no frontmatter; ``body`` is the whole text.

A fence line is ``---`` with optional trailing whitespace; line endings may
be ``\\n``, ``\\r\\n`` or ``\\r``.  Non-string input raises :class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FRONTMATTER_STATUSES", "FrontmatterSplit", "split_frontmatter"]

FENCE = "---"

#: Statuses of a split, in the order they are documented above.
FRONTMATTER_STATUSES = ("present", "missing", "unclosed")


@dataclass(frozen=True)
class FrontmatterSplit:
    """Result of splitting a Markdown document into frontmatter and body."""

    status: str
    frontmatter: str | None
    body: str


def _is_fence(line: str) -> bool:
    return line.rstrip() == FENCE


def split_frontmatter(text: str) -> FrontmatterSplit:
    """Split ``text`` into its ``---`` frontmatter block and body.

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    lines = text.splitlines(keepends=True)
    if not lines or not _is_fence(lines[0]):
        return FrontmatterSplit(status="missing", frontmatter=None, body=text)
    for index in range(1, len(lines)):
        if _is_fence(lines[index]):
            return FrontmatterSplit(
                status="present",
                frontmatter="".join(lines[1:index]),
                body="".join(lines[index + 1 :]),
            )
    return FrontmatterSplit(status="unclosed", frontmatter=None, body=text)
