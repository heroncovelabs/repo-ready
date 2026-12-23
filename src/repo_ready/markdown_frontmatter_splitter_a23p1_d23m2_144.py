"""Split YAML frontmatter (``---`` fenced) from Markdown text.

Distinguishes a missing block (returned as ``has_frontmatter=False``) from an
unclosed one (raises :class:`UnclosedFrontmatterError`).
"""

from __future__ import annotations

from dataclasses import dataclass

FENCE = "---"
_BOM = "\ufeff"


class FrontmatterError(ValueError):
    """Base error for frontmatter problems."""


class UnclosedFrontmatterError(FrontmatterError):
    """Opening fence found but no closing fence."""


@dataclass(frozen=True)
class FrontmatterResult:
    has_frontmatter: bool
    frontmatter: str
    body: str


def _is_fence(line: str) -> bool:
    return line.rstrip(" \t\r\n") == FENCE


def split_frontmatter(text: str) -> FrontmatterResult:
    """Return frontmatter and body.

    Raises TypeError for non-str input and UnclosedFrontmatterError when the
    first line is a fence but no closing fence follows.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text.startswith(_BOM):
        text = text[1:]
    lines = text.splitlines(keepends=True)
    if not lines or not _is_fence(lines[0]):
        return FrontmatterResult(False, "", text)
    for index in range(1, len(lines)):
        if _is_fence(lines[index]):
            front = "".join(lines[1:index])
            body = "".join(lines[index + 1 :])
            return FrontmatterResult(True, front, body)
    raise UnclosedFrontmatterError("frontmatter opened with '---' but never closed")


def has_frontmatter(text: str) -> bool:
    """True if text has a complete frontmatter block; raises if unclosed."""
    return split_frontmatter(text).has_frontmatter
