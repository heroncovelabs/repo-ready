"""Extract Markdown ATX headings and build GitHub-style anchor slugs and a TOC.

Pure standard library.  :func:`extract_headings` scans a Markdown document
line by line and returns a :class:`Heading` for every ATX heading (``#`` to
``######``) that is not inside a fenced code block.  Fences are backtick or
tilde runs of three or more characters, indented by at most three spaces;
a fence is closed by a run of the same character at least as long, with no
info string.  An unclosed fence runs to the end of the document.

Each heading gets a ``slug`` following GitHub's anchor rules: the text is
lower-cased, spaces become hyphens, letters, digits, hyphens and underscores
are kept (Unicode letters included) and everything else is dropped.  Repeated
slugs receive ``-1``, ``-2``, ... suffixes in document order, so anchors are
unique and deterministic.

:func:`render_toc` turns headings into a nested Markdown bullet list whose
links point at those slugs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["MAX_LEVEL", "Heading", "extract_headings", "github_slug", "render_toc"]

MAX_LEVEL = 6

_ATX_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_OPEN_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CLOSE_FENCE_RE = re.compile(r"^ {0,3}(`+|~+)[ \t]*$")
_CLOSING_SEQUENCE_RE = re.compile(r"[ \t]+#+[ \t]*$")


@dataclass(frozen=True)
class Heading:
    """One ATX heading: 1-based ``line``, ``level`` 1-6, stripped ``text`` and ``slug``."""

    level: int
    text: str
    slug: str
    line: int


def github_slug(text: str) -> str:
    """Return the GitHub anchor slug for a heading's text (without de-duplication)."""
    if not isinstance(text, str):
        raise ValueError(f"heading text must be a string, got {text!r}")
    chars: list[str] = []
    for ch in text.lower():
        if ch == " ":
            chars.append("-")
        elif ch.isalnum() or ch in "-_":
            chars.append(ch)
    return "".join(chars)


def _is_closing_fence(line: str, char: str, length: int) -> bool:
    match = _CLOSE_FENCE_RE.match(line)
    return bool(match) and match.group(1)[0] == char and len(match.group(1)) >= length


def _heading_text(raw: str) -> str:
    text = (raw or "").strip()
    if re.fullmatch(r"#+", text):
        return ""
    return _CLOSING_SEQUENCE_RE.sub("", text).strip()


def extract_headings(markdown: str) -> list[Heading]:
    """Return the ATX headings of ``markdown`` outside fenced code blocks, in order.

    Raises :class:`ValueError` when ``markdown`` is not a string.
    """
    if not isinstance(markdown, str):
        raise ValueError(f"markdown must be a string, got {markdown!r}")
    headings: list[Heading] = []
    seen: dict[str, int] = {}
    used: set[str] = set()
    fence_char: str | None = None
    fence_len = 0
    for lineno, line in enumerate(markdown.splitlines(), start=1):
        if fence_char is not None:
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = None
            continue
        opening = _OPEN_FENCE_RE.match(line)
        if opening and not (opening.group(1)[0] == "`" and "`" in opening.group(2)):
            fence_char = opening.group(1)[0]
            fence_len = len(opening.group(1))
            continue
        match = _ATX_RE.match(line)
        if not match:
            continue
        text = _heading_text(match.group(2) or "")
        base = github_slug(text)
        n = seen.get(base, 0)
        slug = base if n == 0 else f"{base}-{n}"
        while slug in used:
            n += 1
            slug = f"{base}-{n}"
        seen[base] = n + 1
        used.add(slug)
        headings.append(Heading(level=len(match.group(1)), text=text, slug=slug, line=lineno))
    return headings


def _check_level(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_LEVEL:
        raise ValueError(f"{name} must be an integer from 1 to {MAX_LEVEL}, got {value!r}")
    return value


def _escape_link_text(text: str) -> str:
    return text.replace("[", "\\[").replace("]", "\\]")


def render_toc(
    headings: Iterable[Heading], *, min_level: int = 1, max_level: int = MAX_LEVEL
) -> str:
    """Render headings between ``min_level`` and ``max_level`` as a nested bullet list.

    Each level is indented two spaces deeper than the level above it, relative
    to ``min_level``.  Returns an empty string when no heading is in range.

    Raises :class:`ValueError` when a level is not an integer from 1 to 6, when
    ``min_level`` is greater than ``max_level``, or when an item is not a
    :class:`Heading`.
    """
    low = _check_level(min_level, "min_level")
    high = _check_level(max_level, "max_level")
    if low > high:
        raise ValueError(f"min_level ({low}) must not exceed max_level ({high})")
    lines: list[str] = []
    for heading in headings:
        if not isinstance(heading, Heading):
            raise ValueError(f"expected Heading instances, got {heading!r}")
        if not low <= heading.level <= high:
            continue
        indent = "  " * (heading.level - low)
        lines.append(f"{indent}- [{_escape_link_text(heading.text)}](#{heading.slug})")
    return "\n".join(lines) + "\n" if lines else ""
