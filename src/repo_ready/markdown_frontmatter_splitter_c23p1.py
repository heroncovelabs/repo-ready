"""Split YAML frontmatter delimited by ``---`` fences from Markdown text.

A frontmatter block starts when the very first line of the document is a
fence (``---``) and ends at the next fence line.  A fence line is ``---``
with optional trailing spaces or tabs; ``\\n`` and ``\\r\\n`` line endings are
both accepted.  A leading UTF-8 byte order mark is ignored.

Three outcomes are distinguished by :func:`split_frontmatter`:

``present``
    The opening fence is followed by a closing fence.  ``frontmatter`` holds
    the raw lines between the fences (including their line endings) and
    ``body`` holds everything after the closing fence line.
``missing``
    The first line is not a fence (or the text is empty).  ``frontmatter`` is
    ``None`` and ``body`` is the original text.
``unclosed``
    The first line is a fence but no closing fence follows.  ``frontmatter``
    is ``None`` and ``body`` is the original text.

:func:`require_frontmatter` raises :class:`MissingFrontmatterError` or
:class:`UnclosedFrontmatterError` for the two failure outcomes.  Non-``str``
input raises :class:`TypeError` in both functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "FENCE",
    "FrontmatterError",
    "FrontmatterSplit",
    "FrontmatterStatus",
    "MissingFrontmatterError",
    "UnclosedFrontmatterError",
    "require_frontmatter",
    "split_frontmatter",
]

FENCE = "---"
_BOM = "\ufeff"
_FENCE_TRAILING = " \t\r"

FrontmatterStatus = Literal["present", "missing", "unclosed"]


class FrontmatterError(ValueError):
    """Base class for frontmatter errors."""


class MissingFrontmatterError(FrontmatterError):
    """Raised when a document does not start with a frontmatter fence."""


class UnclosedFrontmatterError(FrontmatterError):
    """Raised when the opening frontmatter fence has no closing fence."""


@dataclass(frozen=True)
class FrontmatterSplit:
    """Result of splitting a Markdown document into frontmatter and body."""

    status: FrontmatterStatus
    frontmatter: str | None
    body: str


def _is_fence(line: str) -> bool:
    return line.rstrip(_FENCE_TRAILING) == FENCE


def split_frontmatter(text: str) -> FrontmatterSplit:
    """Split ``text`` into its frontmatter block and the remaining body.

    Raises :class:`TypeError` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    source = text[len(_BOM):] if text.startswith(_BOM) else text
    lines = source.split("\n")

    if not _is_fence(lines[0]):
        return FrontmatterSplit(status="missing", frontmatter=None, body=text)

    for index in range(1, len(lines)):
        if _is_fence(lines[index]):
            content_lines = lines[1:index]
            frontmatter = "".join(line + "\n" for line in content_lines)
            body = "\n".join(lines[index + 1 :])
            return FrontmatterSplit(
                status="present", frontmatter=frontmatter, body=body
            )

    return FrontmatterSplit(status="unclosed", frontmatter=None, body=text)


def require_frontmatter(text: str) -> FrontmatterSplit:
    """Return the split result only if the frontmatter block is present.

    Raises :class:`MissingFrontmatterError` when there is no opening fence
    and :class:`UnclosedFrontmatterError` when the closing fence is absent.
    Raises :class:`TypeError` if ``text`` is not a ``str``.
    """
    result = split_frontmatter(text)
    if result.status == "missing":
        raise MissingFrontmatterError("document has no frontmatter block")
    if result.status == "unclosed":
        raise UnclosedFrontmatterError("frontmatter opening fence is never closed")
    return result
