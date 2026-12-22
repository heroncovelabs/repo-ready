"""Split YAML-delimited frontmatter blocks off the top of Markdown text.

A Markdown document may start with a YAML frontmatter block delimited by a
pair of ``---`` fences::

    ---
    title: Hello
    ---
    # Body

:func:`split_frontmatter` returns a :class:`FrontmatterSplit` describing the
three possible outcomes:

* ``status == "present"`` -- a closed block was found; ``frontmatter`` holds
  the raw YAML text between the fences (fences excluded, trailing newline
  stripped) and ``body`` holds everything after the closing fence.
* ``status == "missing"`` -- the document does not start with a ``---`` fence;
  ``frontmatter`` is ``None`` and ``body`` is the input unchanged.
* ``status == "unclosed"`` -- the document starts with a ``---`` fence but no
  closing fence follows; ``frontmatter`` is ``None``, ``body`` is the input
  unchanged and ``error`` explains the problem.

The splitter is purely textual: it never parses YAML and never rewrites the
body, so the result is deterministic and lossless (``frontmatter`` plus
``body`` always reconstruct the original document for ``"present"``).

Only the very first line of the document may open a frontmatter block, and
only a line consisting solely of ``---`` (optionally surrounded by spaces or
tabs) closes it.  A leading UTF-8 byte-order mark is tolerated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "FENCE",
    "FrontmatterSplit",
    "STATUS_MISSING",
    "STATUS_PRESENT",
    "STATUS_UNCLOSED",
    "split_frontmatter",
]

FENCE: Final = "---"

STATUS_PRESENT: Final = "present"
STATUS_MISSING: Final = "missing"
STATUS_UNCLOSED: Final = "unclosed"

_BOM: Final = "\ufeff"
_NEWLINE: Final = "\n"


class FrontmatterError(ValueError):
    """Raised for invalid input passed to :func:`split_frontmatter`."""


@dataclass(frozen=True)
class FrontmatterSplit:
    """Result of :func:`split_frontmatter`.

    ``status`` is one of ``"present"``, ``"missing"`` or ``"unclosed"``.
    ``frontmatter`` is the raw YAML text (``None`` unless ``status`` is
    ``"present"``).  ``body`` is the Markdown text that follows the block, or
    the whole input when no closed block was found.  ``error`` is a short
    human readable explanation for ``"unclosed"`` and ``None`` otherwise.
    ``open_line``/``close_line`` are 1-based line numbers of the fences, or
    ``None`` when the corresponding fence does not exist.
    """

    status: str
    frontmatter: str | None
    body: str
    error: str | None = None
    open_line: int | None = None
    close_line: int | None = None

    @property
    def has_frontmatter(self) -> bool:
        """Return whether a closed frontmatter block was found."""
        return self.status == STATUS_PRESENT

    @property
    def is_unclosed(self) -> bool:
        """Return whether the document opened a fence that never closed."""
        return self.status == STATUS_UNCLOSED


def _is_fence(line: str) -> bool:
    """Return whether ``line`` is a bare ``---`` fence line.

    A trailing carriage return is tolerated so CRLF documents work.
    """
    return line.rstrip("\r").strip(" \t") == FENCE


def _split_lines(text: str) -> list[str]:
    """Split ``text`` into lines, keeping no line terminators."""
    return text.split(_NEWLINE)


def split_frontmatter(markdown_text: str) -> FrontmatterSplit:
    """Split a leading ``---`` delimited YAML block off ``markdown_text``.

    Raises :class:`FrontmatterError` (a :class:`ValueError`) when
    ``markdown_text`` is not a :class:`str`.
    """
    if not isinstance(markdown_text, str):
        raise FrontmatterError(
            f"markdown_text must be a str, got {type(markdown_text).__name__}"
        )

    text = markdown_text
    if text.startswith(_BOM):
        text = text[len(_BOM) :]

    lines = _split_lines(text)
    if not lines or not _is_fence(lines[0]):
        return FrontmatterSplit(
            status=STATUS_MISSING,
            frontmatter=None,
            body=markdown_text,
        )

    for index in range(1, len(lines)):
        if _is_fence(lines[index]):
            frontmatter = _NEWLINE.join(lines[1:index])
            body = _NEWLINE.join(lines[index + 1 :])
            return FrontmatterSplit(
                status=STATUS_PRESENT,
                frontmatter=frontmatter,
                body=body,
                open_line=1,
                close_line=index + 1,
            )

    return FrontmatterSplit(
        status=STATUS_UNCLOSED,
        frontmatter=None,
        body=markdown_text,
        error="frontmatter opened with '---' on line 1 but never closed",
        open_line=1,
    )
