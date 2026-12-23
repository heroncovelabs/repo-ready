"""Wrap prose paragraphs to a fixed column width, preserving structure.

Pure standard library.  :func:`wrap_text` takes a multi-line string and a
column ``width`` and returns the re-wrapped text:

- a prose paragraph (consecutive non-blank, non-bullet lines) is joined and
  re-flowed greedily so that no line exceeds ``width``, except that a single
  word longer than ``width`` is kept whole on its own line;
- the leading indentation of a paragraph is kept on every wrapped line;
- an explicit blank line (empty or whitespace-only) is kept as an empty line;
- a bullet item starts with an optional indent, a marker (``-``, ``*``, ``+``,
  ``1.`` or ``1)``) and the whitespace that follows it.  The prefix is kept on
  the first line, and wrapped continuation lines are indented to the width of
  that prefix.  Following non-blank, non-bullet lines belong to the item;
- trailing whitespace on each line is removed and the final newline of the
  input (if any) is preserved.

Invalid arguments raise :class:`ValueError`.
"""

from __future__ import annotations

import re

__all__ = ["wrap_text"]

_BULLET_RE = re.compile(r"^([ \t]*)([-*+]|\d+[.)])([ \t]+|$)(.*)$")


def _validate_width(width: object) -> int:
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError(f"width must be an integer, got {width!r}")
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    return width


def _render_block(first: str, cont: str, words: list[str], width: int) -> list[str]:
    """Greedily wrap ``words`` behind ``first`` (then ``cont``) prefixes."""
    if not words:
        return [first.rstrip()]
    lines: list[str] = []
    prefix = first
    current: list[str] = []
    for word in words:
        candidate = prefix + " ".join(current + [word])
        if current and len(candidate) > width:
            lines.append(prefix + " ".join(current))
            prefix = cont
            current = [word]
        else:
            current.append(word)
    lines.append(prefix + " ".join(current))
    return lines


def wrap_text(text: str, width: int = 80) -> str:
    """Return ``text`` re-wrapped to ``width`` columns.

    Raises :class:`ValueError` when ``text`` is not a string or ``width`` is
    not an integer of at least 1.
    """
    width = _validate_width(width)
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {text!r}")

    output: list[str] = []
    # Open block: (first-line prefix, continuation prefix, words).
    block: tuple[str, str, list[str]] | None = None

    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            if block is not None:
                output.extend(_render_block(*block, width))
                block = None
            output.append("")
            continue

        match = _BULLET_RE.match(line)
        if match is not None:
            if block is not None:
                output.extend(_render_block(*block, width))
            indent, marker, spacing, body = match.groups()
            first = indent + marker + spacing
            block = (first, " " * len(first), body.split())
            continue

        words = line.split()
        if block is None:
            indent = line[: len(line) - len(line.lstrip())]
            block = (indent, indent, words)
        else:
            block[2].extend(words)

    if block is not None:
        output.extend(_render_block(*block, width))
    return "\n".join(output)
