"""Extract Markdown headings and build a table of contents with GitHub-style anchors.

Pure standard library. Only ATX headings (``# Title`` through ``###### Title``) are
recognised; setext (underlined) headings are ignored. Lines inside fenced code blocks
(backtick or tilde fences) are never treated as headings. Output is deterministic:
the same input always yields the same headings, slugs and table of contents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Heading", "build_toc", "extract_headings", "github_slug"]

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_CLOSING_HASHES_RE = re.compile(r"(^|[ \t]+)#+$")


@dataclass(frozen=True)
class Heading:
    """A Markdown heading.

    ``line`` is the 1-based line number in the source, ``level`` is 1 to 6 and
    ``slug`` is the unique GitHub-style anchor (without the leading ``#``).
    """

    level: int
    text: str
    slug: str
    line: int


def github_slug(text: str) -> str:
    """Return the GitHub-style anchor slug for heading text.

    The text is lower-cased, every whitespace character becomes a hyphen, and every
    character that is not a letter, digit, hyphen or underscore is dropped. Duplicate
    handling is not applied here; see :func:`extract_headings`.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    chars: list[str] = []
    for ch in text.strip().lower():
        if ch.isspace():
            chars.append("-")
        elif ch.isalnum() or ch in "-_":
            chars.append(ch)
    return "".join(chars)


def _clean_heading(raw: str) -> str:
    # Strip optional closing hashes such as "## Title ##" and surrounding whitespace.
    return _CLOSING_HASHES_RE.sub("", raw).strip()


def _unique_slug(base: str, used: set[str], counts: dict[str, int]) -> str:
    # The first occurrence keeps the bare slug; later ones get -1, -2, ... skipping any
    # candidate already taken by an earlier heading.
    if base not in used:
        used.add(base)
        counts[base] = 1
        return base
    n = counts.get(base, 1)
    while True:
        candidate = f"{base}-{n}"
        n += 1
        if candidate not in used:
            break
    counts[base] = n
    used.add(candidate)
    return candidate


def extract_headings(markdown: str) -> list[Heading]:
    """Return the ATX headings of ``markdown`` in document order with unique slugs.

    Raises ``TypeError`` if ``markdown`` is not a ``str``.
    """
    if not isinstance(markdown, str):
        raise TypeError(f"markdown must be str, not {type(markdown).__name__}")

    headings: list[Heading] = []
    used: set[str] = set()
    counts: dict[str, int] = {}
    open_fence: tuple[str, int] | None = None  # (fence character, fence length)

    for lineno, line in enumerate(markdown.splitlines(), 1):
        fence = _FENCE_RE.match(line)
        if open_fence is not None:
            if fence:
                marker = fence.group(2)
                if (
                    marker[0] == open_fence[0]
                    and len(marker) >= open_fence[1]
                    and fence.group(3).strip() == ""
                ):
                    open_fence = None
            continue

        if fence and not (fence.group(2)[0] == "`" and "`" in fence.group(3)):
            open_fence = (fence.group(2)[0], len(fence.group(2)))
            continue

        match = _HEADING_RE.match(line)
        if match is None:
            continue
        text = _clean_heading(match.group(2) or "")
        slug = _unique_slug(github_slug(text), used, counts)
        headings.append(Heading(level=len(match.group(1)), text=text, slug=slug, line=lineno))

    return headings


def _check_level(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not 1 <= value <= 6:
        raise ValueError(f"{name} must be between 1 and 6, got {value}")


def _escape_link_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def build_toc(markdown: str, *, min_level: int = 1, max_level: int = 6) -> str:
    """Return a nested Markdown bullet list linking to headings within the level range.

    Each entry is indented by two spaces per level below ``min_level``. The result ends
    with a newline, or is the empty string when no heading matches.

    Raises ``TypeError`` for non-``str`` input or non-``int`` levels, and ``ValueError``
    when a level is outside 1..6 or ``min_level`` is greater than ``max_level``.
    """
    _check_level("min_level", min_level)
    _check_level("max_level", max_level)
    if min_level > max_level:
        raise ValueError(f"min_level ({min_level}) must not exceed max_level ({max_level})")

    lines = [
        f"{'  ' * (heading.level - min_level)}- [{_escape_link_text(heading.text)}](#{heading.slug})"
        for heading in extract_headings(markdown)
        if min_level <= heading.level <= max_level
    ]
    if not lines:
        return ""
    return "\n".join(lines) + "\n"
