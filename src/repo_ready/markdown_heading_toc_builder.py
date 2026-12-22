"""Extract Markdown headings (ignoring fenced code) and build GitHub-style slugs.

Pure standard library.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["Heading", "extract_headings", "slugify", "build_toc"]

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CLOSING_RE = re.compile(r"(^|[ \t]+)#+$")


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    slug: str
    line: int


def slugify(text: str) -> str:
    """GitHub-style slug: lowercase, drop punctuation, spaces to hyphens."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        if ch in " \t-":
            out.append("-" if ch == "-" else "-")
        elif ch == "_" or ch.isalnum():
            out.append(ch)
        elif unicodedata.category(ch).startswith("M"):
            out.append(ch)
    return "".join(out)


def extract_headings(markdown: str) -> list[Heading]:
    """Return headings in document order with unique slugs (-1, -2 suffixes)."""
    if not isinstance(markdown, str):
        raise TypeError("markdown must be a str")
    headings: list[Heading] = []
    used: set[str] = set()
    counts: dict[str, int] = {}
    fence: tuple[str, int] | None = None
    for lineno, line in enumerate(markdown.splitlines(), 1):
        m = _FENCE_RE.match(line)
        if fence is not None:
            if (
                m
                and m.group(1)[0] == fence[0]
                and len(m.group(1)) >= fence[1]
                and m.group(2).strip() == ""
            ):
                fence = None
            continue
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = (m.group(1)[0], len(m.group(1)))
            continue
        h = _HEADING_RE.match(line)
        if not h:
            continue
        text = _CLOSING_RE.sub("", h.group(2) or "").strip()
        base = slugify(text)
        slug = base
        n = counts.get(base, 0)
        while slug in used:
            n += 1
            slug = f"{base}-{n}"
        counts[base] = n
        used.add(slug)
        headings.append(Heading(len(h.group(1)), text, slug, lineno))
    return headings


def build_toc(markdown: str, min_level: int = 1, max_level: int = 6) -> str:
    """Render a nested bullet-list table of contents."""
    for name, v in (("min_level", min_level), ("max_level", max_level)):
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 6:
            raise ValueError(f"{name} must be an integer between 1 and 6")
    if min_level > max_level:
        raise ValueError("min_level must not exceed max_level")
    items = [h for h in extract_headings(markdown) if min_level <= h.level <= max_level]
    return "\n".join(
        f"{'  ' * (h.level - min_level)}- [{h.text}](#{h.slug})" for h in items
    )
