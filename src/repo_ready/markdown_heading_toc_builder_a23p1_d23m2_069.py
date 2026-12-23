"""Extract Markdown headings and build a table of contents with GitHub-style anchors.

Pure standard library and deterministic: the result depends only on the input text.

ATX (``## Title``) and Setext (``Title`` over ``===`` or ``---``) headings are
recognised. Fenced and indented code blocks, HTML comment blocks and YAML front
matter are ignored. Headings nested in block quotes or list items, and raw HTML
``<h1>``-style headings, are not extracted.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass

__all__ = ["Heading", "build_toc", "extract_headings", "github_slug"]


@dataclass(frozen=True)
class Heading:
    """A heading: level 1-6, Markdown source text, 1-based line and unique anchor."""

    level: int
    text: str
    line: int
    slug: str


_ATX_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})")
_QUOTE_RE = re.compile(r"^ {0,3}(?:> ?)+")
_LIST_RE = re.compile(r"^ {0,3}(?:[-+*]|(\d{1,9})[.)])(?:[ \t]+|$)")
_BREAK_RE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_OTHER_BLOCK_RE = re.compile(
    r"^ {0,3}(?:\||</?(?:address|article|aside|blockquote|details|dialog|div|dl|"
    r"fieldset|figure|footer|form|h[1-6]|header|hr|main|nav|ol|p|pre|section|"
    r"summary|table|ul)(?=[\s/>]|$))",
    re.IGNORECASE,
)
_DEFINITION_RE = re.compile(r"^ {0,3}\[((?:\\.|[^\]\\])+)\]:[ \t]*\S")

# Constructs whose content must not be touched by later inline processing.
_PROTECT_RE = re.compile(
    r"(?P<escape>\\[!-/:-@\[-`{-~])"
    r"|(?<!`)(?P<ticks>`+)(?!`)(?P<code>.+?)(?<!`)(?P=ticks)(?!`)"
    r"|<(?P<auto>[A-Za-z][A-Za-z0-9+.-]+:[^<>\s]*|[^<>\s@]+@[^<>\s@]+)>"
)
_PLACEHOLDER_RE = re.compile("\x00(\\d+)\x01")
_LABEL = r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]"
_TARGET = r"\((?:[^()]|\([^()]*\))*\)"
_IMAGE_RE = re.compile("!" + _LABEL + _TARGET)
_LINK_RE = re.compile(_LABEL + _TARGET)
_REFERENCE_RE = re.compile(r"(!?)" + _LABEL + r"\[([^\[\]]*)\]")
_TAG_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>")
_UNDERSCORE_RE = re.compile(r"(?<!\w)(_+)(?![\s_])(.+?)(?<![\s_])\1(?!\w)")


def _normalise_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def _protect(text: str) -> tuple[str, list[re.Match[str]]]:
    saved: list[re.Match[str]] = []

    def stash(match: re.Match[str]) -> str:
        saved.append(match)
        return f"\x00{len(saved) - 1}\x01"

    return _PROTECT_RE.sub(stash, text.replace("\x00", "").replace("\x01", "")), saved


def _strip_links(text: str, references: Collection[str]) -> str:
    """Drop images and replace links with their label."""

    def reference(match: re.Match[str]) -> str:
        bang, label, target = match.groups()
        if _normalise_label(target or label) not in references:
            return match.group(0)
        return "" if bang else label

    text = _IMAGE_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    return _REFERENCE_RE.sub(reference, text)


def _plain_text(markdown: str, references: Collection[str] = ()) -> str:
    """Approximate the text content of a rendered heading."""
    text, saved = _protect(markdown)
    text = _TAG_RE.sub("", _strip_links(text, references))
    count = 1
    while count:
        text, count = _UNDERSCORE_RE.subn(r"\2", text)
    text = html.unescape(text)

    def restore(match: re.Match[str]) -> str:
        original = saved[int(match.group(1))]
        if original.group("escape"):
            return original.group("escape")[1]
        if original.group("auto") is not None:
            return original.group("auto")
        code = original.group("code")
        if code.startswith(" ") and code.endswith(" ") and code.strip():
            return code[1:-1]
        return code

    return _PLACEHOLDER_RE.sub(restore, text)


def _link_label(markdown: str, references: Collection[str]) -> str:
    """Keep inline formatting but remove anything that would break a TOC link."""
    text, saved = _protect(markdown)
    text = _strip_links(text, references).replace("[", "\\[").replace("]", "\\]")
    # A trailing lone backslash would escape the closing bracket of the link.
    if (len(text) - len(text.rstrip("\\"))) % 2:
        text += "\\"
    return _PLACEHOLDER_RE.sub(lambda m: saved[int(m.group(1))].group(0), text).strip()


def _slugify(text: str) -> str:
    kept = []
    for char in text.lower():
        category = unicodedata.category(char)
        if char in " -" or category[0] in "LM" or category in ("Nd", "Nl", "Pc"):
            kept.append(char)
    return "".join(kept).replace(" ", "-")


def github_slug(text: str) -> str:
    """Return the GitHub-style anchor for one heading's Markdown source.

    No duplicate suffix is applied; :func:`extract_headings` does that. The
    result may be empty, for example for a heading made only of punctuation.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return _slugify(_plain_text(text.strip()))


def _front_matter_end(lines: list[str]) -> int:
    """Return the number of leading lines taken by YAML front matter."""
    if len(lines) < 2 or lines[0].rstrip() != "---" or not lines[1].strip():
        return 0
    for index in range(1, len(lines)):
        if lines[index].rstrip() in ("---", "..."):
            return index + 1
    return 0


def _scan(lines: list[str]) -> tuple[list[tuple[int, str, int]], set[str]]:
    """Return ``(level, source, line)`` headings and defined reference labels."""
    found: list[tuple[int, str, int]] = []
    references: set[str] = set()
    paragraph: list[tuple[int, str]] = []
    in_container = False  # lazy continuation of a list, quote, table or HTML block
    fence = ""
    fence_indent = 0  # content column of a list item that opened the fence
    fence_quoted = False
    in_comment = False

    for number, line in enumerate(lines[_front_matter_end(lines) :], 1 + _front_matter_end(lines)):
        if fence:
            quote = _QUOTE_RE.match(line)
            indent = len(line) - len(line.lstrip(" "))
            left_quote = fence_quoted and not quote
            left_item = bool(line.strip()) and indent < fence_indent
            if not (left_quote or left_item):
                body = line[quote.end() :] if fence_quoted else line[fence_indent:]
                closing = _FENCE_RE.match(body)
                if (
                    closing
                    and closing.group(1).startswith(fence)
                    and not body[closing.end() :].strip()
                ):
                    fence = ""
                continue
            fence = ""  # the enclosing block ended, and the fence with it

        if in_comment:
            in_comment = "-->" not in line
            continue
        if line.lstrip(" ").startswith("<!--") and len(line) - len(line.lstrip(" ")) < 4:
            in_comment = "-->" not in line[line.index("<!--") + 4 :]
            paragraph, in_container = [], False
            continue

        if not line.strip():
            paragraph, in_container = [], False
            continue

        quote = _QUOTE_RE.match(line)
        body = line[quote.end() :] if quote else line
        item = None if _BREAK_RE.match(body) else _LIST_RE.match(body)
        if item:
            body = body[item.end() :]
        opening = _FENCE_RE.match(body)
        if opening:
            fence = opening.group(1)
            fence_indent = item.end() if item else 0
            fence_quoted = quote is not None
            paragraph, in_container = [], quote is not None or item is not None
            continue

        atx = _ATX_RE.match(line)
        if atx:
            source = re.sub(r"(^|[ \t]+)#+$", "", atx.group(2) or "").strip()
            found.append((len(atx.group(1)), source, number))
            paragraph, in_container = [], False
            continue

        setext = _SETEXT_RE.match(line)
        if setext and paragraph:
            level = 1 if setext.group(1)[0] == "=" else 2
            source = " ".join(part.strip() for _, part in paragraph)
            found.append((level, source, paragraph[0][0]))
            paragraph = []
            continue

        if _BREAK_RE.match(line):
            paragraph, in_container = [], False
            continue

        starts_item = item is not None and (
            not paragraph or (bool(body) and item.group(1) in (None, "1"))
        )
        if quote or starts_item or _OTHER_BLOCK_RE.match(line):
            paragraph, in_container = [], True
            continue

        if not paragraph:
            definition = _DEFINITION_RE.match(line)
            if definition:
                references.add(_normalise_label(definition.group(1)))
                continue
            if in_container or line.expandtabs(4).startswith("    "):
                continue
        paragraph.append((number, line))

    return found, references


def _extract(markdown_text: str) -> tuple[list[Heading], set[str]]:
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a str")
    text = markdown_text.removeprefix("\ufeff")
    # Split on Markdown line endings only; str.splitlines() also splits on U+2028 etc.
    found, references = _scan(re.split(r"\r\n|\r|\n", text))

    headings: list[Heading] = []
    used: dict[str, int] = {}  # anchor -> last suffix tried for it
    for level, source, line in found:
        base = _slugify(_plain_text(source, references))
        slug = base
        while slug in used:
            used[base] += 1
            slug = f"{base}-{used[base]}"
        used[slug] = 0
        headings.append(Heading(level, source, line, slug))
    return headings, references


def extract_headings(markdown_text: str) -> list[Heading]:
    """Return all headings in document order with GitHub-unique anchors."""
    return _extract(markdown_text)[0]


def build_toc(markdown_text: str, *, min_level: int = 1, max_level: int = 6) -> str:
    """Return a nested Markdown list linking to the headings in the level range.

    Anchors are numbered over all headings, so filtering never changes them.
    Headings without visible text or anchor are omitted. The result ends with a
    newline, or is empty when no heading qualifies.
    """
    if not 1 <= min_level <= max_level <= 6:
        raise ValueError("levels must satisfy 1 <= min_level <= max_level <= 6")

    headings, references = _extract(markdown_text)
    entries: list[str] = []
    parents: list[int] = []  # levels of the enclosing entries
    for heading in headings:
        if not min_level <= heading.level <= max_level:
            continue
        label = _link_label(heading.text, references)
        if not label or not heading.slug:
            continue
        while parents and parents[-1] >= heading.level:
            parents.pop()
        entries.append(f"{'  ' * len(parents)}- [{label}](#{heading.slug})\n")
        parents.append(heading.level)
    return "".join(entries)
