"""Deterministic word wrapping that keeps paragraph and bullet structure.

``wrap_text`` reflows prose to a fixed column width:

- blank (or whitespace-only) lines are kept, one for one, as empty lines;
- consecutive lines with the same indentation form a paragraph, and every
  wrapped line keeps that indentation;
- a bullet (``-``, ``*``, ``+``, ``1.`` or ``1)`` followed by a space or tab)
  keeps its prefix exactly, and wrapped lines hang under the bullet text;
- lines indented further than a bullet's marker continue that bullet.

Runs of spaces and tabs between words collapse to a single space.  A word
longer than the available width is never split, and no line is broken right
before a word that would then read as a bullet marker (such a word stays with
the one before it), so either may exceed the width.  Tabs in a prefix advance
to the next multiple of eight columns.  Width is counted in code points.

The input is treated as plain prose: other Markdown constructs such as fenced
code, tables or headings get no special handling.
"""

from __future__ import annotations

import re

__all__ = ["wrap_text"]

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_SPACE_RE = re.compile(r"[ \t]+")
_MARKER = r"(?:[-*+]|\d{1,9}[.)])"
_MARKER_RE = re.compile(_MARKER)
_BULLET_RE = re.compile(
    rf"^(?P<prefix>(?P<indent>[ \t]*){_MARKER}(?:[ \t]+|$))(?P<body>.*)$"
)


def wrap_text(text: str, width: int = 80) -> str:
    """Return ``text`` wrapped to at most ``width`` columns.

    Line endings are normalized to ``\\n``; a final newline is present in the
    result only if ``text`` ends with one.

    Raises :class:`TypeError` if ``text`` is not a string or ``width`` is not
    an integer, and :class:`ValueError` if ``width`` is less than 1.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(width, int) or isinstance(width, bool):
        raise TypeError("width must be an int")
    if width < 1:
        raise ValueError("width must be at least 1")

    lines = _NEWLINE_RE.split(text)
    ends_with_newline = len(lines) > 1 and lines[-1] == ""
    if ends_with_newline:
        lines.pop()

    output: list[str] = []
    prefix = ""
    words: list[str] = []
    # Indentation of the open block; ``None`` when no block is open.
    indent: int | None = None
    is_bullet = False

    def flush() -> None:
        nonlocal indent
        if indent is not None:
            output.extend(_fill(prefix, words, is_bullet, width))
            indent = None

    for line in lines:
        if not line.strip(" \t\f\v"):
            flush()
            output.append("")
            continue

        bullet = _BULLET_RE.match(line)
        if bullet is not None:
            flush()
            prefix = bullet["prefix"]
            indent = _columns(bullet["indent"])
            is_bullet = True
            words = []
            body = bullet["body"]
        else:
            body = line.lstrip(" \t")
            leading = line[: len(line) - len(body)]
            column = _columns(leading)
            continues = indent is not None and (
                column > indent if is_bullet else column == indent
            )
            if not continues:
                flush()
                prefix = leading
                indent = column
                is_bullet = False
                words = []

        for word in _SPACE_RE.split(body):
            if not word:
                continue
            if words and _MARKER_RE.fullmatch(word):
                words[-1] = f"{words[-1]} {word}"
            else:
                words.append(word)

    flush()
    return "\n".join(output) + ("\n" if ends_with_newline else "")


def _columns(prefix: str) -> int:
    """Return the number of columns ``prefix`` occupies."""
    return len(prefix.expandtabs(8))


def _fill(prefix: str, words: list[str], is_bullet: bool, width: int) -> list[str]:
    """Greedily fill ``words`` into lines that start with ``prefix``."""
    if not words:
        return [prefix.rstrip(" \t")]
    if is_bullet and not prefix.endswith((" ", "\t")):
        # The marker stood alone and its text started on the next line.
        prefix += " "
    start = _columns(prefix)
    hanging = " " * start if is_bullet else prefix

    lines: list[str] = []
    current = prefix + words[0]
    length = start + len(words[0])
    for word in words[1:]:
        if length + 1 + len(word) <= width:
            current = f"{current} {word}"
            length += 1 + len(word)
        else:
            lines.append(current)
            current = hanging + word
            length = start + len(word)
    lines.append(current)
    return lines
