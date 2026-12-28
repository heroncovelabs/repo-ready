"""Validate archive member lists (variant d28d-024).

Checks members for path traversal, absolute paths, symlinks, duplicate
entries and a total size budget.  Stdlib only.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class ManifestError(ValueError):
    """Raised for malformed input."""


@dataclass(frozen=True)
class Member:
    path: str
    size: int = 0
    is_symlink: bool = False


@dataclass(frozen=True)
class Issue:
    path: str
    code: str


@dataclass(frozen=True)
class Report:
    issues: tuple[Issue, ...]
    total_size: int

    @property
    def ok(self) -> bool:
        return not self.issues


def _normalize(path: str) -> str:
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    return "/".join(parts)


def validate_manifest(members: Iterable[Member], max_total_size: int) -> Report:
    if isinstance(max_total_size, bool) or not isinstance(max_total_size, int):
        raise ManifestError("max_total_size must be an int")
    if max_total_size < 0:
        raise ManifestError("max_total_size must be >= 0")
    issues: list[Issue] = []
    seen: set[str] = set()
    total = 0
    for m in members:
        if not isinstance(m, Member):
            raise ManifestError("members must be Member instances")
        if not isinstance(m.path, str) or not m.path or "\x00" in m.path:
            raise ManifestError("invalid member path")
        if isinstance(m.size, bool) or not isinstance(m.size, int) or m.size < 0:
            raise ManifestError("invalid member size")
        if not isinstance(m.is_symlink, bool):
            raise ManifestError("is_symlink must be bool")
        raw = m.path.replace("\\", "/")
        if raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
            issues.append(Issue(m.path, "absolute"))
        if ".." in raw.split("/"):
            issues.append(Issue(m.path, "traversal"))
        if m.is_symlink:
            issues.append(Issue(m.path, "symlink"))
        norm = _normalize(m.path)
        if norm in seen:
            issues.append(Issue(m.path, "duplicate"))
        seen.add(norm)
        total += m.size
    if total > max_total_size:
        issues.append(Issue("", "size_budget"))
    issues.sort(key=lambda i: (i.path, i.code))
    return Report(tuple(issues), total)
