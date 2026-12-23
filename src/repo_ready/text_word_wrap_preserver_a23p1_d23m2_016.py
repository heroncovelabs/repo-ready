"""Wrap prose paragraphs to a fixed column width.

The input is split into blocks:

* Blank (whitespace-only) lines are preserved verbatim as empty lines, so the
  number of explicit blank lines between blocks never changes.
* A bullet line (``-``, ``*``, ``+``, ``1.`` or ``1)`` followed by whitespace,
  optionally indented) starts a bullet block.  Following non-blank, non-bullet
  lines indented deeper than the bullet are joined into the same item.  The
  wrapped item keeps its indent and marker on the first line; continuation
  lines are hanging-indented to align with the item text.
* Any other run of non-blank lines forms a paragraph.  The paragraph keeps the
  leading indentation of its first line on every wrapped line.

Words are never split or hyphenated; a word longer than the available width
is placed alone on its own line.  Tabs are expanded to four-column stops
before processing.  A trailing newline in the input is kept in the output.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field

TAB_SIZE = 4

_BULLET_RE = re.compile(r"^(?P<indent>[ ]*)(?P<marker>[-*+]|\d+[.)])[ ]+(?P<text>\S.*)$")


@dataclass
class _Block:
    """A paragraph or bullet item awaiting wrapping."""

    first_prefix: str
    rest_prefix: str
    indent_width: int
    is_bullet: bool
    words: list[str] = field(default_factory=list)


def _leading_width(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _wrap_block(block: _Block, width: int) -> list[str]:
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


def wrap_text(text: str, width: int) -> str:
    """Return ``text`` with paragraphs and bullet items wrapped to ``width`` columns.

    Raises:
        TypeError: if ``text`` is not a ``str`` or ``width`` is not an ``int``.
        ValueError: if ``width`` is less than 1 or too narrow to hold any text
            after a paragraph indent or bullet prefix.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be an int, got {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")

    output: list[str] = []
    block: _Block | None = None

    def flush() -> None:
        nonlocal block
        if block is not None:
            output.extend(_wrap_block(block, width))
            block = None

    for raw_line in text.splitlines():
        line = raw_line.expandtabs(TAB_SIZE).rstrip()
        if not line:
            flush()
            output.append("")
            continue

        bullet = _BULLET_RE.match(line)
        if bullet is not None:
            flush()
            first_prefix = f"{bullet['indent']}{bullet['marker']} "
            block = _Block(
                first_prefix=first_prefix,
                rest_prefix=" " * len(first_prefix),
                indent_width=len(bullet["indent"]),
                is_bullet=True,
                words=bullet["text"].split(),
            )
            continue

        indent_width = _leading_width(line)
        if block is not None and (
            not block.is_bullet or indent_width > block.indent_width
        ):
            block.words.extend(line.split())
            continue

        flush()
        indent = " " * indent_width
        block = _Block(
            first_prefix=indent,
            rest_prefix=indent,
            indent_width=indent_width,
            is_bullet=False,
            words=line.split(),
        )

    flush()
    result = "\n".join(output)
    if text.endswith(("\n", "\r")):
        result += "\n"
    return result
