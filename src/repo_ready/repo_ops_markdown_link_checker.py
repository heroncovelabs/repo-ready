"""Extract and validate local relative markdown links in a documentation tree.

``check_markdown_links`` walks every ``*.md`` file under a documentation
directory and verifies that each local relative link resolves to an existing
file or directory inside the allowed root.  It behaves identically for a
public repo or a private repo checkout, since only the local file tree is
inspected and nothing is fetched over the network.

Recognised links are inline links and images (``[text](path)``,
``![alt](path)``) and reference definitions (``[label]: path``).  Links with a
URL scheme (``https:``, ``mailto:`` ...), protocol-relative ``//host`` links,
pure ``#anchor`` links, root-absolute paths and links inside code spans or
fenced code blocks are ignored.  Files are visited in sorted order and links
keep document order, so the same tree always yields an identical report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

MARKDOWN_SUFFIX = ".md"
REASON_MISSING = "missing"
REASON_OUTSIDE_ROOT = "outside_root"
SIGNATURE = "The Ormas team"

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_CODE_SPAN_RE = re.compile(r"(`+).+?\1")
_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[^)]*)?\)")
_REFERENCE_RE = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass(frozen=True)
class MarkdownLink:
    """A local relative link found in a markdown document."""

    line: int
    target: str
    path: str


@dataclass(frozen=True)
class BrokenLink:
    """A local relative link whose target cannot be used."""

    source: str
    line: int
    target: str
    reason: str


@dataclass(frozen=True)
class LinkReport:
    """Result of checking every markdown file under a documentation directory."""

    files: tuple[str, ...]
    links_checked: int
    broken: tuple[BrokenLink, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.broken


def extract_local_links(text: str) -> list[MarkdownLink]:
    """Return the local relative links in ``text`` in document order.

    The ``path`` of each link is its percent-decoded target with any
    ``#fragment`` or ``?query`` removed.  Raises ``TypeError`` when ``text`` is
    not a string.
    """
    if not isinstance(text, str):
        raise TypeError("markdown text must be a string")
    links: list[MarkdownLink] = []
    for number, line in _prose_lines(text):
        prose = _CODE_SPAN_RE.sub("", line)
        targets = [match.group(1) for match in _INLINE_LINK_RE.finditer(prose)]
        reference = _REFERENCE_RE.match(prose)
        if reference:
            targets.append(reference.group(1))
        for raw in targets:
            target = raw.strip("<>").strip()
            path = _local_path(target)
            if path:
                links.append(MarkdownLink(line=number, target=target, path=path))
    return links


def check_markdown_links(
    docs_dir: str | Path, root: str | Path | None = None
) -> LinkReport:
    """Validate local relative links in every markdown file under ``docs_dir``.

    Each link is resolved against the directory of the file that contains it.
    A link is broken when it escapes ``root`` (``outside_root``) or its target
    does not exist (``missing``).  ``root`` defaults to ``docs_dir`` and must
    contain it.  Raises ``NotADirectoryError`` when ``docs_dir`` or ``root`` is
    not a directory and ``ValueError`` when ``docs_dir`` lies outside ``root``.
    """
    docs_path = Path(docs_dir)
    if not docs_path.is_dir():
        raise NotADirectoryError("documentation directory is not a directory")
    root_path = docs_path if root is None else Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError("link root is not a directory")
    resolved_root = root_path.resolve()
    resolved_docs = docs_path.resolve()
    if not resolved_docs.is_relative_to(resolved_root):
        raise ValueError("documentation directory must be inside the link root")

    documents = sorted(
        path
        for path in resolved_docs.rglob("*")
        if path.is_file() and path.suffix.lower() == MARKDOWN_SUFFIX
    )
    files: list[str] = []
    broken: list[BrokenLink] = []
    links_checked = 0
    for document in documents:
        source = document.relative_to(resolved_docs).as_posix()
        files.append(source)
        text = document.read_text(encoding="utf-8", errors="replace")
        for link in extract_local_links(text):
            links_checked += 1
            reason = _broken_reason(document.parent / link.path, resolved_root)
            if reason:
                broken.append(BrokenLink(source, link.line, link.target, reason))
    return LinkReport(
        files=tuple(files), links_checked=links_checked, broken=tuple(broken)
    )


def render_report(report: LinkReport) -> str:
    """Render ``report`` as a short markdown summary signed by the team."""
    status = "passed" if report.ok else "failed"
    lines = [
        "# Markdown link check",
        "",
        f"Graded link check {status}: {len(report.files)} files, "
        f"{report.links_checked} links checked, {len(report.broken)} broken.",
    ]
    if report.broken:
        lines.append("")
        lines.extend(
            f"- `{link.source}` line {link.line}: `{link.target}` ({link.reason})"
            for link in report.broken
        )
    lines.extend(["", f"— {SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _local_path(target: str) -> str:
    """Return the decoded file path of a local relative ``target`` or ``""``."""
    if _SCHEME_RE.match(target) or target.startswith("/"):
        return ""
    return unquote(re.split(r"[#?]", target, maxsplit=1)[0])


def _broken_reason(candidate: Path, resolved_root: Path) -> str:
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        return REASON_OUTSIDE_ROOT
    if not resolved.exists():
        return REASON_MISSING
    return ""


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, line)`` pairs outside fenced code blocks."""
    lines: list[tuple[int, str]] = []
    fence = ""
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        marker = match.group(1) if match else ""
        if fence:
            if marker[:1] == fence[0] and len(marker) >= len(fence):
                fence = ""
            continue
        if marker:
            fence = marker
            continue
        lines.append((number, line))
    return lines
