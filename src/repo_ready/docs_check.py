"""Check that a repository ships the essential documentation files.

``check_repo_docs`` inspects a repository root and reports:

- whether ``README.md`` exists, is non-empty and contains a markdown heading
  (ATX ``# Title`` or setext ``Title`` underlined with ``===``/``---``);
- whether a license file (``LICENSE``, ``LICENCE`` or ``COPYING``, with any
  extension) exists at the root;
- whether a ``CONTRIBUTING`` or ``SECURITY`` document exists at the root, in
  ``.github/`` or in ``docs/`` (only a warning when absent);
- relative markdown links and images in ``README.md`` whose target file does
  not exist or points outside the repository.

Links with a URL scheme (``https:``, ``mailto:`` ...), pure ``#anchor`` links,
root-absolute paths and links inside code spans or fenced code blocks are
ignored.  File names are matched case-insensitively, file lookups are sorted
and broken links keep document order, so the same tree always yields an
identical report.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

README_NAME = "readme.md"
LICENSE_STEMS = ("license", "licence", "copying")
COMMUNITY_STEMS = ("contributing", "security")
COMMUNITY_DIRS = (".", ".github", "docs")

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+\S|[ \t]*$)")
_SETEXT_UNDERLINE_RE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
_CODE_SPAN_RE = re.compile(r"(`+).+?\1")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[^)]*)?\)")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def check_repo_docs(root: str | Path) -> dict[str, Any]:
    """Return a documentation report for the repository at ``root``.

    The result has the keys ``readme`` (``path``, ``exists``, ``non_empty``,
    ``has_heading``), ``license`` (path or ``None``), ``community_docs``
    (sorted relative paths), ``broken_links`` (``{"line", "target"}`` entries
    in document order), ``errors`` and ``warnings`` (message lists) and
    ``ok`` (true when there are no errors).  Raises ``NotADirectoryError``
    when ``root`` is not a directory.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError("repository root is not a directory")

    errors: list[str] = []
    warnings: list[str] = []

    readme = _find_file(root_path, lambda name: name.lower() == README_NAME)
    readme_report: dict[str, Any] = {
        "path": readme.name if readme else None,
        "exists": readme is not None,
        "non_empty": False,
        "has_heading": False,
    }
    broken_links: list[dict[str, Any]] = []
    if readme is None:
        errors.append("README.md is missing")
    else:
        text = readme.read_text(encoding="utf-8", errors="replace")
        readme_report["non_empty"] = bool(text.strip())
        readme_report["has_heading"] = _has_heading(text)
        if not readme_report["non_empty"]:
            errors.append("README.md is empty")
        elif not readme_report["has_heading"]:
            errors.append("README.md has no markdown heading")
        broken_links = _broken_links(text, root_path)
        for link in broken_links:
            errors.append(
                f"README.md line {link['line']}: broken link to {link['target']}"
            )

    license_file = _find_file(root_path, lambda name: _stem(name) in LICENSE_STEMS)
    if license_file is None:
        errors.append("LICENSE file is missing")

    community_docs = sorted(
        path.relative_to(root_path).as_posix()
        for directory in COMMUNITY_DIRS
        for path in _find_files(root_path / directory, _is_community_doc)
    )
    if not community_docs:
        warnings.append("no CONTRIBUTING or SECURITY document found")

    return {
        "ok": not errors,
        "readme": readme_report,
        "license": license_file.name if license_file else None,
        "community_docs": community_docs,
        "broken_links": broken_links,
        "errors": errors,
        "warnings": warnings,
    }


def _stem(name: str) -> str:
    return name.split(".", 1)[0].lower()


def _is_community_doc(name: str) -> bool:
    return _stem(name) in COMMUNITY_STEMS


def _find_files(directory: Path, matches: Callable[[str], bool]) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir() if path.is_file() and matches(path.name)
    )


def _find_file(directory: Path, matches: Callable[[str], bool]) -> Path | None:
    found = _find_files(directory, matches)
    return found[0] if found else None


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


def _has_heading(text: str) -> bool:
    previous = ""
    for _, line in _prose_lines(text):
        if _ATX_HEADING_RE.match(line):
            return True
        if previous.strip() and _SETEXT_UNDERLINE_RE.match(line):
            return True
        previous = line
    return False


def _broken_links(text: str, root: Path) -> list[dict[str, Any]]:
    resolved_root = root.resolve()
    broken: list[dict[str, Any]] = []
    for number, line in _prose_lines(text):
        for match in _LINK_RE.finditer(_CODE_SPAN_RE.sub("", line)):
            target = match.group(1).strip("<>").strip()
            path = unquote(re.split(r"[#?]", target, maxsplit=1)[0])
            if not path or _SCHEME_RE.match(target) or path.startswith("/"):
                continue
            resolved = (root / path).resolve()
            if not resolved.is_relative_to(resolved_root) or not resolved.exists():
                broken.append({"line": number, "target": target})
    return broken
