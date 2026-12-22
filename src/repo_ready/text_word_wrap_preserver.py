"""Wrap prose paragraphs to a fixed width while keeping document layout.

``wrap_preserving_layout`` re-flows the prose of a plain-text or Markdown-like
document to a fixed column width while keeping its structure intact:

- explicit blank lines are preserved one-for-one;
- bullet items (``-``, ``*``, ``+``, ``1.`` or ``1)`` markers) keep their
  indentation and marker, and their continuation lines are aligned under the
  item's text;
- paragraphs keep the indentation of their first line on every wrapped line;
- fenced code blocks (``` or ~~~) are copied through untouched;
- a word longer than the width is never split; it is placed on its own line.

The function is pure and deterministic: the same input always yields the same
output, and wrapping already-wrapped text is a no-op.  Invalid arguments raise
:class:`TypeError` or :class:`ValueError` rather than being coerced.
"""

from __future__ import annotations

import re

__all__ = ["DEFAULT_WIDTH", "wrap_preserving_layout"]

DEFAULT_WIDTH = 80

_BULLET_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[-*+]|\d+[.)])(?P<gap>[ \t]+)(?P<body>.*)$"
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})")


def _validate_width(width: object) -> int:
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be an int, not {type(width).__name__}")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    return width


def _wrap_words(words: list[str], width: int, first: str, cont: str) -> list[str]:
    """Greedily pack ``words`` into lines no wider than ``width`` when possible."""
    if not words:
        return [first.rstrip()]
    lines: list[str] = []
    line = first + words[0]
    for word in words[1:]:
        if len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = cont + word
    lines.append(line)
    return lines


def wrap_preserving_layout(text: str, width: int = DEFAULT_WIDTH) -> str:
    """Re-flow the prose in ``text`` to ``width`` columns, preserving layout.

    Args:
        text: The document to wrap.  Lines are separated by ``"\\n"``.
        width: Maximum target line length in characters (at least 1).

    Returns:
        The wrapped document.  A trailing newline in ``text`` is kept.

    Raises:
        TypeError: If ``text`` is not a ``str`` or ``width`` is not an ``int``.
        ValueError: If ``width`` is less than 1.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    width = _validate_width(width)

    trailing_newline = text.endswith("\n")
    source = text[:-1] if trailing_newline else text
    lines = source.split("\n")

    out: list[str] = []
    # Current open block: (first prefix, continuation prefix, words, is_bullet)
    block: tuple[str, str, list[str], bool] | None = None
    bullet_indent = 0
    fence: str | None = None

    def flush() -> None:
        nonlocal block
        if block is not None:
            first, cont, words, _ = block
            out.extend(_wrap_words(words, width, first, cont))
            block = None

    for line in lines:
        if fence is not None:
            out.append(line)
            stripped = line.strip()
            if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
                fence = None
            continue

        if not line.strip():
            flush()
            out.append("")
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match is not None:
            flush()
            fence = fence_match.group("fence")
            out.append(line)
            continue

        bullet_match = _BULLET_RE.match(line)
        if bullet_match is not None:
            flush()
            indent = bullet_match.group("indent")
            first = indent + bullet_match.group("marker") + bullet_match.group("gap")
            bullet_indent = len(indent)
            body_words = bullet_match.group("body").split()
            block = (first, " " * len(first), body_words, True)
            continue

        leading = line[: len(line) - len(line.lstrip(" \t"))]
        words = line.split()
        if block is not None and block[3] and len(leading) > bullet_indent:
            # Indented continuation of the open bullet item.
            block[2].extend(words)
            continue
        if block is not None and not block[3]:
            # Continuation of an open paragraph; keep its first-line indent.
            block[2].extend(words)
            continue
        flush()
        block = (leading, leading, words, False)

    flush()

    result = "\n".join(out)
    if trailing_newline:
        result += "\n"
    return result
