"""Split a ``---``-delimited YAML frontmatter block from Markdown text.

Pure standard library. The frontmatter is returned as raw text; it is not
parsed or validated as YAML.

A fence is a line holding exactly ``---``, optionally followed by spaces or
tabs. The opening fence must be the first line (a leading UTF-8 byte order
mark is ignored); the next fence line closes the block. Lines end with
``\\n``, ``\\r\\n`` or ``\\r``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from enum import Enum

__all__ = ["FrontmatterResult", "FrontmatterStatus", "split_frontmatter"]

_FENCE = "---"
_BOM = "\ufeff"


class FrontmatterStatus(str, Enum):
    """Outcome of looking for a frontmatter block."""

    PRESENT = "present"
    MISSING = "missing"
    UNCLOSED = "unclosed"


@dataclass(frozen=True)
class FrontmatterResult:
    """Result of :func:`split_frontmatter`.

    Attributes:
      status: whether the block is present, missing or unclosed.
      frontmatter: raw text between the fences with its line endings kept
          (``""`` for an empty block), or None unless status is PRESENT.
      body: text after the closing fence line. When status is not PRESENT this
          is the whole input, unchanged.
      body_line: 1-based input line number on which ``body`` starts.
    """

    status: FrontmatterStatus
    frontmatter: str | None
    body: str
    body_line: int


def _is_fence(line: str) -> bool:
    return line.rstrip("\r\n").rstrip(" \t") == _FENCE


def split_frontmatter(markdown_text: str) -> FrontmatterResult:
    """Split ``markdown_text`` into frontmatter and body.

    Raises TypeError if ``markdown_text`` is not a str.
    """
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a str")

    # newline="" splits on \n, \r\n and \r only, and keeps the endings as-is.
    stream = io.StringIO(markdown_text.removeprefix(_BOM), newline="")
    if not _is_fence(stream.readline()):
        return FrontmatterResult(FrontmatterStatus.MISSING, None, markdown_text, 1)

    block: list[str] = []
    # The opening fence is line 1, so the block starts on line 2.
    for lineno, line in enumerate(iter(stream.readline, ""), 2):
        if _is_fence(line):
            return FrontmatterResult(
                FrontmatterStatus.PRESENT, "".join(block), stream.read(), lineno + 1
            )
        block.append(line)

    return FrontmatterResult(FrontmatterStatus.UNCLOSED, None, markdown_text, 1)
