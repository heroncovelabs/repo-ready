"""Wrap prose paragraphs to a fixed column width without losing structure.

``wrap_text`` reflows plain text so no line exceeds ``width`` columns where
that is possible, while keeping the layout a reader relies on:

* Blank lines (including whitespace-only lines) are kept as empty lines, so
  paragraph breaks survive exactly, in the same number.
* A paragraph is a run of consecutive non-blank, non-bullet lines.  Its words
  are reflowed and every output line keeps the first line's indentation.
* A bullet line starts with optional indentation followed by ``-``, ``*``,
  ``+``, or a number with ``.`` or ``)`` and at least one space.  The prefix
  (indentation plus marker) stays on the first line and wrapped lines are
  hung under the item's text.  Following non-bullet lines indented deeper than
  the marker are treated as continuation lines of that item.

Words longer than the available room are never split; they sit on a line of
their own.  Tabs are expanded to :data:`TAB_SIZE` columns before wrapping.
Line endings are normalised to ``\\n`` and a trailing newline on the input is
kept.  Only the standard library is used and output is fully deterministic.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

__all__ = [
    "DEFAULT_WIDTH",
    "TAB_SIZE",
    "wrap_text",
]

DEFAULT_WIDTH = 72
TAB_SIZE = 4

_BULLET_RE = re.compile(r"^(?P<indent>[ ]*)(?P<marker>[-*+]|\d+[.)])[ ]+(?P<body>\S.*)$")


@dataclass(frozen=True)
class _Block:
    """A unit of output: a blank line, or words wrapped under two prefixes."""

    first_prefix: str
    rest_prefix: str
    words: tuple[str, ...]
    blank: bool = False


def _indent_width(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_blocks(lines: list[str]) -> list[_Block]:
    blocks: list[_Block] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            blocks.append(_Block("", "", (), blank=True))
            index += 1
            continue

        bullet = _BULLET_RE.match(line)
        if bullet:
            first_prefix = f"{bullet['indent']}{bullet['marker']} "
            words = bullet["body"].split()
            marker_indent = len(bullet["indent"])
            index += 1
            while index < len(lines):
                follow = lines[index]
                if (
                    not follow.strip()
                    or _BULLET_RE.match(follow)
                    or _indent_width(follow) <= marker_indent
                ):
                    break
                words.extend(follow.split())
                index += 1
            blocks.append(_Block(first_prefix, " " * len(first_prefix), tuple(words)))
            continue

        prefix = " " * _indent_width(line)
        words = line.split()
        index += 1
        while index < len(lines):
            follow = lines[index]
            if not follow.strip() or _BULLET_RE.match(follow):
                break
            words.extend(follow.split())
            index += 1
        blocks.append(_Block(prefix, prefix, tuple(words)))
    return blocks


def _render_block(block: _Block, width: int) -> list[str]:
    if block.blank:
        return [""]
    if len(block.first_prefix) >= width or len(block.rest_prefix) >= width:
        raise ValueError(
            f"width {width} leaves no room for text after prefix {block.first_prefix!r}"
        )
    wrapper = textwrap.TextWrapper(
        width=width,
        initial_indent=block.first_prefix,
        subsequent_indent=block.rest_prefix,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapper.wrap(" ".join(block.words))


def wrap_text(text: str, width: int = DEFAULT_WIDTH) -> str:
    """Return ``text`` with paragraphs and bullets wrapped to ``width`` columns.

    Raises ``TypeError`` when ``text`` is not a ``str`` or ``width`` is not an
    ``int`` (``bool`` is rejected), and ``ValueError`` when ``width`` is not
    positive or is too narrow to fit any text after a line's prefix.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be an int, got {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be positive, got {width}")
    if not text:
        return ""

    lines = [line.expandtabs(TAB_SIZE).rstrip() for line in text.splitlines()]
    output: list[str] = []
    for block in _parse_blocks(lines):
        output.extend(_render_block(block, width))
    result = "\n".join(output)
    if text.endswith(("\n", "\r")):
        result += "\n"
    return result
