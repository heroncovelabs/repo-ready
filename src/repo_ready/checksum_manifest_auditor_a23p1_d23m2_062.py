"""Audit sha256sum manifest text.

Checks digest formatting, duplicate paths and path-traversal safety.
Pure standard library; output is deterministic (issues sorted by line).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

__all__ = ["Issue", "ManifestReport", "audit_manifest", "path_problem"]

_LINE_RE = re.compile(r"^([^ ]+) [ *](.*)$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class Issue:
    line: int
    code: str
    message: str


@dataclass(frozen=True)
class ManifestReport:
    entries: tuple[tuple[str, str], ...]  # (digest, normalized path), valid only
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def path_problem(path: str) -> Optional[str]:
    """Return a problem code for an unsafe path, or None if it is safe."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if path == "":
        return "empty-path"
    if "\x00" in path:
        return "nul-in-path"
    if path.startswith(("/", "\\")) or _DRIVE_RE.match(path):
        return "absolute-path"
    if ".." in path.replace("\\", "/").split("/"):
        return "path-traversal"
    return None


def _normalize(path: str) -> str:
    parts = [p for p in path.split("/") if p not in ("", ".")]
    return "/".join(parts)


def audit_manifest(text: str) -> ManifestReport:
    """Audit manifest ``text``. Raises TypeError if ``text`` is not a str.

    Blank lines are skipped; every other line must be
    ``<64 lowercase hex>  <path>`` (or ``<digest> *<path>``).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    issues: list[Issue] = []
    entries: list[tuple[str, str]] = []
    seen: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.strip() == "":
            continue
        match = _LINE_RE.match(line)
        if match is None:
            issues.append(Issue(number, "malformed-line", "line is not '<digest>  <path>'"))
            continue
        digest, path = match.groups()
        bad = False
        if not _DIGEST_RE.match(digest):
            issues.append(Issue(number, "invalid-digest", "digest must be 64 lowercase hex characters"))
            bad = True
        problem = path_problem(path)
        if problem is not None:
            issues.append(Issue(number, problem, f"unsafe path: {path!r}"))
            bad = True
        if bad:
            continue
        norm = _normalize(path)
        if norm == "":
            issues.append(Issue(number, "empty-path", "path is empty after normalization"))
            continue
        if norm in seen:
            issues.append(
                Issue(number, "duplicate-path", f"{norm!r} already listed on line {seen[norm]}")
            )
            continue
        seen[norm] = number
        entries.append((digest, norm))
    return ManifestReport(tuple(entries), tuple(issues))
