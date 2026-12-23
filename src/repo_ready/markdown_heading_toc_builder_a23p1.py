"""Extract Markdown headings and build a table of contents with GitHub-style anchors.

Pure standard library. Fenced code blocks are excluded from heading detection, and
anchors follow GitHub's rules: lowercase, punctuation removed, spaces turned into
hyphens, and duplicate anchors suffixed with ``-1``, ``-2``, and so on.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["Heading", "build_toc", "extract_headings", "github_slug"]

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


@dataclass(frozen=True)
class Heading:
    """A Markdown ATX heading outside fenced code blocks."""

    level: int
    text: str
    line: int
    slug: str


def _require_str(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")


def _check_level(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not 1 <= value <= 6:
        raise ValueError(f"{name} must be between 1 and 6, got {value}")


def _clean_heading(text: str) -> str:
    # Strip optional closing hashes such as "## Title ##".
    return re.sub(r"(^|[ \t]+)#+$", "", text).strip()


def _plain_text(text: str) -> str:
    # Rendered text drops link targets, so "[Docs](url) guide" becomes "Docs guide".
    return _LINK_RE.sub(lambda match: match.group(1), text)


def _keep_slug_char(ch: str) -> bool:
    if ch in "- ":
        return True
    category = unicodedata.category(ch)
    # Letters, combining marks, decimal digits and connector punctuation (e.g. "_").
    return category[0] in "LM" or category in ("Nd", "Pc")


def github_slug(text: str) -> str:
    """Return the GitHub-style anchor slug for the rendered heading ``text``.

    Duplicate suffixes are not applied here; see :func:`extract_headings`.
    """
    _require_str("text", text)
    kept = "".join(ch for ch in text.lower() if _keep_slug_char(ch))
    return kept.replace(" ", "-")


def _assign_slugs(texts: list[str]) -> list[str]:
    seen: set[str] = set()
    slugs: list[str] = []
    for text in texts:
        base = github_slug(_plain_text(text))
        slug = base
        suffix = 0
        while slug in seen:
            suffix += 1
            slug = f"{base}-{suffix}"
        seen.add(slug)
        slugs.append(slug)
    return slugs


def extract_headings(markdown: str) -> list[Heading]:
    """Return every ATX heading in ``markdown`` in document order.

    Headings inside fenced code blocks are ignored. An unclosed fence runs to the
    end of the document, as in CommonMark. Slugs are unique across the document.
    """
    _require_str("markdown", markdown)

    found: list[tuple[int, str, int]] = []  # (level, text, line)
    fence_char = ""
    fence_len = 0

    for lineno, line in enumerate(_LINE_SPLIT_RE.split(markdown), 1):
        fence = _FENCE_RE.match(line)
        if fence_char:
            if (
                fence
                and fence.group(1)[0] == fence_char
                and len(fence.group(1)) >= fence_len
                and fence.group(2).strip() == ""
            ):
                fence_char = ""
            continue

        if fence and not (fence.group(1)[0] == "`" and "`" in fence.group(2)):
            fence_char = fence.group(1)[0]
            fence_len = len(fence.group(1))
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            found.append((len(heading.group(1)), _clean_heading(heading.group(2) or ""), lineno))

    slugs = _assign_slugs([text for _, text, _ in found])
    return [
        Heading(level=level, text=text, line=lineno, slug=slug)
        for (level, text, lineno), slug in zip(found, slugs)
    ]


def _escape_link_text(text: str) -> str:
    return text.replace("[", "\\[").replace("]", "\\]")


def build_toc(markdown: str, *, min_level: int = 1, max_level: int = 6) -> str:
    """Render a nested Markdown bullet list linking to headings in ``markdown``.

    Only headings whose level lies between ``min_level`` and ``max_level`` (inclusive)
    are listed. Each list item is indented two spaces per level below the shallowest
    listed heading. Anchors match those from :func:`extract_headings`, so they are
    the same whether or not a level filter is applied. Returns ``""`` when no heading
    is listed.
    """
    _require_str("markdown", markdown)
    _check_level("min_level", min_level)
    _check_level("max_level", max_level)
    if min_level > max_level:
        raise ValueError(f"min_level ({min_level}) must not exceed max_level ({max_level})")

    listed = [
        heading
        for heading in extract_headings(markdown)
        if min_level <= heading.level <= max_level
    ]
    if not listed:
        return ""

    base = min(heading.level for heading in listed)
    lines = [
        f"{'  ' * (heading.level - base)}- [{_escape_link_text(_plain_text(heading.text))}](#{heading.slug})"
        for heading in listed
    ]
    return "\n".join(lines) + "\n"
