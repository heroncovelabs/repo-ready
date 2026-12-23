"""Split YAML frontmatter delimited by ``---`` fences from Markdown text.

Pure standard library.  :func:`split_frontmatter` inspects the start of a
Markdown document and reports one of three outcomes via
:attr:`FrontmatterSplit.status`:

- ``"present"``: the first line is an opening ``---`` fence and a later line
  closes it with ``---``.  ``frontmatter`` holds the text between the fences
  (line endings preserved, fence lines excluded) and ``body`` holds everything
  after the closing fence line.
- ``"missing"``: the first line is not an opening fence (or the text is
  empty).  ``frontmatter`` is ``None`` and ``body`` is the whole text.
- ``"unclosed"``: the first line is an opening fence but no closing fence
  follows.  ``frontmatter`` is ``None`` and ``body`` is the whole text.

A fence is a line that is exactly ``---`` at column 0, optionally followed by
spaces or tabs and the line terminator.  Line endings may be ``\\n`` or
``\\r\\n``.  Only the first closing fence is used.

Raises :class:`TypeError` when the input is not a ``str``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["STATUSES", "FrontmatterSplit", "split_frontmatter"]

FENCE = "---"

#: Possible outcomes of :func:`split_frontmatter`.
STATUSES = ("present", "missing", "unclosed")


@dataclass(frozen=True)
class FrontmatterSplit:
    """Result of splitting a Markdown document into frontmatter and body."""

    status: str
    frontmatter: str | None
    body: str


def _split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only, keeping terminators; no other line breaks."""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _is_fence(line: str) -> bool:
    return line.rstrip("\r\n").rstrip(" \t") == FENCE


def split_frontmatter(text: str) -> FrontmatterSplit:
    """Split ``text`` into its ``---`` delimited frontmatter and body.

    Returns a :class:`FrontmatterSplit` whose ``status`` distinguishes a
    document with no opening fence (``"missing"``) from one whose opening
    fence is never closed (``"unclosed"``).

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    lines = _split_lines(text)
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
