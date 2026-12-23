"""Wrap prose paragraphs to a fixed column width.

Rules:
- Explicit blank lines (empty or whitespace-only) are preserved as empty lines.
- A paragraph is a run of non-blank lines. Its words are re-flowed greedily so
  that every line is at most ``width`` characters long, unless a single word is
  longer than ``width``, in which case that word is placed alone on its line.
- Indented bullet items (``-``, ``*``, ``+`` or ``N.`` / ``N)`` markers) start a
  new paragraph. The bullet prefix (indent, marker and one space) is kept on the
  first line and continuation lines are indented to align with the item text.
  Non-blank lines following a bullet are treated as continuation of that item.
- Prose paragraphs keep the leading indentation of their first line on every
  wrapped line.
- A trailing newline in the input is preserved in the output.
"""

from __future__ import annotations

import re

__all__ = ["wrap_text"]

_BULLET_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")


class _Paragraph:
    """A run of words sharing a first-line prefix and a continuation prefix."""

    __slots__ = ("first_indent", "next_indent", "words")

    def __init__(self, first_indent: str, next_indent: str) -> None:
        self.first_indent = first_indent
        self.next_indent = next_indent
        self.words: list[str] = []


def _validate(text: object, width: object) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an int")
    if width < 1:
        raise ValueError("width must be at least 1")


def _flow(paragraph: _Paragraph, width: int) -> list[str]:
    """Greedily wrap the paragraph's words to lines no wider than ``width``."""
    if not paragraph.words:
        return [paragraph.first_indent.rstrip()]

    lines: list[str] = []
    current = paragraph.first_indent + paragraph.words[0]
    for word in paragraph.words[1:]:
        if len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = paragraph.next_indent + word
    lines.append(current)
    return lines


def wrap_text(text: str, width: int) -> str:
    """Wrap ``text`` so that prose lines fit within ``width`` columns.

    Args:
        text: The input text; lines are separated by ``"\\n"``.
        width: The maximum line length (at least 1).

    Returns:
        The re-wrapped text with blank lines and bullet prefixes preserved.

    Raises:
        TypeError: If ``text`` is not a str or ``width`` is not an int.
        ValueError: If ``width`` is less than 1.
    """
    _validate(text, width)

    output: list[str] = []
    current: _Paragraph | None = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            output.extend(_flow(current, width))
            current = None

    for line in text.split("\n"):
        if not line.strip():
            flush()
            output.append("")
            continue

        bullet = _BULLET_RE.match(line)
        if bullet is not None:
            flush()
            indent, marker, rest = bullet.group(1), bullet.group(2), bullet.group(3)
            first_indent = f"{indent}{marker} "
            current = _Paragraph(first_indent, " " * len(first_indent))
            current.words.extend(rest.split())
        elif current is None:
            indent = line[: len(line) - len(line.lstrip())]
            current = _Paragraph(indent, indent)
            current.words.extend(line.split())
        else:
            current.words.extend(line.split())

    flush()
    return "\n".join(output)
