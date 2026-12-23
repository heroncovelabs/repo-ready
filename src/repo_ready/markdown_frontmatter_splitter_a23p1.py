"""Split YAML frontmatter delimited by ``---`` fences from Markdown text.

Pure standard library.  :func:`split_frontmatter` inspects the start of a
Markdown document and reports one of three outcomes via
:attr:`FrontmatterSplit.status`:

- ``present``: the first line is a ``---`` fence and a later line closes it
  with another ``---`` fence.  ``frontmatter`` holds the lines between the
  fences (line endings kept) and ``body`` holds everything after the closing
  fence line.
- ``missing``: the first line is not a ``---`` fence, so the document has no
  frontmatter at all.  ``frontmatter`` is ``None`` and ``body`` is the whole
  text.
- ``unclosed``: the first line opens with ``---`` but no closing fence follows.
  ``frontmatter`` is ``None`` and ``body`` is the whole text, so nothing is lost.

A fence is a line whose content is exactly ``---`` apart from trailing
whitespace; indented or longer dash runs are not fences.  Matching is
deterministic and never raises for well-typed input.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FENCE",
    "STATUSES",
    "STATUS_MISSING",
    "STATUS_PRESENT",
    "STATUS_UNCLOSED",
    "FrontmatterSplit",
    "split_frontmatter",
]

FENCE = "---"

STATUS_PRESENT = "present"
STATUS_MISSING = "missing"
STATUS_UNCLOSED = "unclosed"

#: Every possible status value.
STATUSES = (STATUS_PRESENT, STATUS_MISSING, STATUS_UNCLOSED)


@dataclass(frozen=True)
class FrontmatterSplit:
    """Result of splitting a Markdown document; see the module docstring."""

    status: str
    frontmatter: str | None
    body: str

    @property
    def has_frontmatter(self) -> bool:
        """True only when a complete, closed frontmatter block was found."""
        return self.status == STATUS_PRESENT


def _is_fence(line: str) -> bool:
    return line.rstrip() == FENCE


def split_frontmatter(text: str) -> FrontmatterSplit:
    """Split ``text`` into frontmatter and body, distinguishing missing from unclosed.

    Raises :class:`TypeError` when ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    lines = text.splitlines(keepends=True)
    if not lines or not _is_fence(lines[0]):
        return FrontmatterSplit(STATUS_MISSING, None, text)
    for index in range(1, len(lines)):
        if _is_fence(lines[index]):
            frontmatter = "".join(lines[1:index])
            body = "".join(lines[index + 1 :])
            return FrontmatterSplit(STATUS_PRESENT, frontmatter, body)
    return FrontmatterSplit(STATUS_UNCLOSED, None, text)
