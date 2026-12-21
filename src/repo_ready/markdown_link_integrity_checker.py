"""Offline relative Markdown link and anchor integrity checker.

``check_markdown_links`` scans Markdown files in a public repo or private repo
checkout and verifies that every internal documentation reference resolves:

- ``missing-file``   -- a relative link points at a file or directory that
  does not exist;
- ``missing-anchor`` -- the link points at a Markdown file (or the same file
  for ``#fragment`` links) that has no matching heading or explicit anchor;
- ``escapes-root``   -- the link resolves outside the checked root.

Inline links, images, and reference definitions are checked.  Fenced code
blocks and inline code spans are ignored, as are external references
(``http:``, ``mailto:`` and any other URL scheme, plus ``//host`` links).
Heading anchors follow the GitHub slug convention, including ``-1``, ``-2``
suffixes for duplicates, and ``<a name=...>`` / ``id=...`` anchors count too.

No network access is used; only the Python standard library.  Output is
sorted, so identical inputs always give identical reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

__all__ = [
    "LinkIssue",
    "check_markdown_links",
    "extract_anchors",
    "extract_links",
    "render_link_report",
    "slugify_heading",
]

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1")
_INLINE_LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*(<[^>]*>|[^\s)]*)")
_REF_DEF_RE = re.compile(r"^ {0,3}\[[^\]]+\]:[ \t]*(<[^>]*>|\S+)")
_HTML_ANCHOR_RE = re.compile(r"""<a\s[^>]*?(?:name|id)\s*=\s*["']([^"']+)["']""", re.I)
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_MD_SUFFIXES = (".md", ".markdown")


@dataclass(frozen=True)
class LinkIssue:
    """One broken reference."""

    source: str
    line: int
    target: str
    kind: str
    message: str


def _strip_code_spans(line: str) -> str:
    return _CODE_SPAN_RE.sub(lambda m: " " * len(m.group(0)), line)


def _body_lines(text: str):
    """Yield ``(line_number, line)`` for lines outside fenced code blocks."""
    fence = None
    for number, line in enumerate(text.splitlines(), start=1):
        m = _FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                continue
            yield number, line
        elif (
            m
            and m.group(1)[0] == fence[0]
            and len(m.group(1)) >= len(fence)
            and not line.strip().strip(fence[0])
        ):
            fence = None


def slugify_heading(text: str) -> str:
    """Return the GitHub-style anchor slug for heading ``text``."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").replace("*", "")
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def extract_anchors(text: str) -> set[str]:
    """Return every anchor a Markdown document exposes (lower-cased)."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}

    def add(heading: str) -> None:
        slug = slugify_heading(heading)
        n = counts.get(slug, 0)
        counts[slug] = n + 1
        anchors.add(slug if n == 0 else f"{slug}-{n}")

    previous = ""
    for _, line in _body_lines(text):
        for a in _HTML_ANCHOR_RE.findall(line):
            anchors.add(a.lower())
        m = _ATX_RE.match(line)
        if m:
            add(m.group(2))
            previous = ""
            continue
        if (
            _SETEXT_RE.match(line)
            and previous.strip()
            and not previous.lstrip().startswith(("#", ">", "-", "*"))
        ):
            add(previous)
            previous = ""
            continue
        previous = line
    return anchors


def extract_links(text: str) -> list[tuple[int, str]]:
    """Return ``(line, target)`` pairs for links outside code."""
    found: list[tuple[int, str]] = []
    for number, line in _body_lines(text):
        m = _REF_DEF_RE.match(line)
        if m:
            found.append((number, m.group(1).strip("<>")))
            continue
        for lm in _INLINE_LINK_RE.finditer(_strip_code_spans(line)):
            target = lm.group(1).strip("<>")
            if target:
                found.append((number, target))
    return found


def _is_external(target: str) -> bool:
    return target.startswith("//") or bool(_SCHEME_RE.match(target))


def check_markdown_links(
    root: str | Path, files: list[str] | None = None
) -> list[LinkIssue]:
    """Check Markdown files under ``root``; return issues sorted by location.

    ``files`` optionally limits the scan to the given root-relative paths.
    """
    root_path = Path(root).resolve()
    if files is None:
        sources = sorted(
            p
            for p in root_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in _MD_SUFFIXES
            and not any(part.startswith(".") for part in p.relative_to(root_path).parts)
        )
    else:
        sources = sorted((root_path / f).resolve() for f in files)

    anchor_cache: dict[Path, set[str]] = {}

    def anchors_of(path: Path) -> set[str]:
        if path not in anchor_cache:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                anchor_cache[path] = extract_anchors(text)
            except OSError:
                anchor_cache[path] = set()
        return anchor_cache[path]

    issues: list[LinkIssue] = []
    for src in sources:
        try:
            rel_src = src.relative_to(root_path).as_posix()
            text = src.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        for line, raw in extract_links(text):
            if _is_external(raw):
                continue
            path_part, _, fragment = raw.partition("#")
            path_part = unquote(path_part.split("?", 1)[0])
            fragment = unquote(fragment).lower()
            if not path_part:
                dest = src
            elif path_part.startswith("/"):
                dest = (root_path / path_part.lstrip("/")).resolve()
            else:
                dest = (src.parent / path_part).resolve()
            if dest != root_path and root_path not in dest.parents:
                issues.append(
                    LinkIssue(rel_src, line, raw, "escapes-root",
                              "link resolves outside the repo root")
                )
                continue
            if not dest.exists():
                issues.append(
                    LinkIssue(rel_src, line, raw, "missing-file",
                              f"no such file: {path_part}")
                )
                continue
            if fragment and dest.is_file() and dest.suffix.lower() in _MD_SUFFIXES:
                if fragment not in anchors_of(dest):
                    issues.append(
                        LinkIssue(rel_src, line, raw, "missing-anchor",
                                  f"no heading or anchor '#{fragment}'")
                    )
    return sorted(issues, key=lambda i: (i.source, i.line, i.target, i.kind))


def render_link_report(issues: list[LinkIssue]) -> str:
    """Render issues as deterministic plain text."""
    if not issues:
        return "Markdown link integrity: OK (0 issues)\n"
    lines = [f"Markdown link integrity: {len(issues)} issue(s)"]
    lines += [
        f"{i.source}:{i.line}: [{i.kind}] {i.target} - {i.message}" for i in issues
    ]
    return "\n".join(lines) + "\n"
