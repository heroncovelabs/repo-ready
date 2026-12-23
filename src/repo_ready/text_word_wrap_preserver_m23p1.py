"""Wrap prose paragraphs to a fixed width while preserving document structure.

Explicit blank lines are kept as they are. Bullet items (``-``, ``*``, ``+``,
``1.`` and ``1)``) keep their indentation and marker, and their continuation
lines are indented to line up with the item text. Words are never split, so an
over-long word stays alone on its line.

Pure standard library. Output is deterministic for a given input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["DEFAULT_WIDTH", "wrap_text"]

DEFAULT_WIDTH = 72

_BULLET_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[-*+]|\d+[.)])[ \t]+(?P<body>.*)$"
)


@dataclass
class _Block:
    """A paragraph or bullet item being collected before it is filled."""

    first: str  # prefix for the first output line
    rest: str  # prefix for every continuation line
    words: list[str] = field(default_factory=list)


def _check_width(width: object) -> int:
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an int")
    if width < 1:
        raise ValueError("width must be at least 1")
    return width


def _fill(block: _Block, width: int) -> list[str]:
    if not block.words:
        return [block.first.rstrip()]
    lines: list[str] = []
    line = block.first + block.words[0]
    for word in block.words[1:]:
        if len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = block.rest + word
    lines.append(line)
    return lines


def wrap_text(text: str, width: int = DEFAULT_WIDTH) -> str:
    """Wrap prose in ``text`` to at most ``width`` columns.

    Raises TypeError when ``text`` is not a str or ``width`` is not an int
    (booleans are rejected), and ValueError when ``width`` is less than 1.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    limit = _check_width(width)

    out: list[str] = []
    current: _Block | None = None
    for raw in text.split("\n"):
        if not raw.strip():
            if current is not None:
                out.extend(_fill(current, limit))
                current = None
            out.append("")
            continue

        bullet = _BULLET_RE.match(raw)
        if bullet is not None:
            if current is not None:
                out.extend(_fill(current, limit))
            indent = bullet.group("indent")
            marker = bullet.group("marker")
            current = _Block(
                first=f"{indent}{marker} ",
                rest=indent + " " * (len(marker) + 1),
                words=bullet.group("body").split(),
            )
            continue

        if current is None:
            indent = raw[: len(raw) - len(raw.lstrip(" \t"))]
            current = _Block(first=indent, rest=indent)
        current.words.extend(raw.split())

    if current is not None:
        out.extend(_fill(current, limit))
    return "\n".join(out)
