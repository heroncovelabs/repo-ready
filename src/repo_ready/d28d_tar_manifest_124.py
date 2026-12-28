"""Validate an archive member list before anything is extracted.

``validate_manifest`` checks a list of ``ManifestEntry`` records (as read from
a tar index, for example) against a ``ManifestPolicy`` and reports:

- ``unsafe_path``: absolute paths, drive letters, backslashes, NUL bytes,
  empty names, or ``..`` components that would escape the extraction root;
- ``symlink``: symbolic links when the policy forbids them;
- ``link_escape``: symlink or hardlink targets that resolve outside the root;
- ``duplicate``: a normalised path that appears more than once;
- ``member_too_large``: a single member over ``max_member_bytes``;
- ``total_too_large``: the summed size over ``max_total_bytes``;
- ``too_many_members``: more entries than ``max_members``.

Paths are compared after normalisation (``./`` and repeated or trailing
slashes removed).  Violations are sorted by path, then code, so identical
inputs always produce an identical ``ManifestReport``.  Malformed records or
policies raise ``TarManifestError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

KINDS = ("file", "dir", "symlink", "hardlink")
LINK_KINDS = frozenset({"symlink", "hardlink"})

# Archive-level violations are reported against this pseudo path.
ARCHIVE_PATH = ""


class TarManifestError(ValueError):
    """Raised when a manifest record or policy is malformed."""


def _require_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TarManifestError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TarManifestError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member: its path, size in bytes, kind, and link target."""

    path: str
    size: int = 0
    kind: str = "file"
    link_target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str):
            raise TarManifestError(f"path must be a str, got {type(self.path).__name__}")
        _require_count("size", self.size)
        if self.kind not in KINDS:
            raise TarManifestError(f"kind must be one of {', '.join(KINDS)}, got {self.kind!r}")
        if self.kind in LINK_KINDS:
            if not isinstance(self.link_target, str) or not self.link_target:
                raise TarManifestError(f"{self.kind} {self.path!r} needs a non-empty link_target")
        elif self.link_target is not None:
            raise TarManifestError(f"{self.kind} {self.path!r} must not have a link_target")


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by ``validate_manifest``; ``None`` disables a limit."""

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        for name in ("max_member_bytes", "max_total_bytes", "max_members"):
            value = getattr(self, name)
            if value is not None:
                _require_count(name, value)
        if not isinstance(self.allow_symlinks, bool):
            raise TarManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True)
class Violation:
    """One problem found in the manifest."""

    path: str
    code: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of ``validate_manifest``; ``violations`` is sorted."""

    member_count: int
    total_bytes: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _is_rooted_or_odd(path: str) -> bool:
    """Return whether ``path`` is empty, absolute, drive-qualified, or has NUL/backslash."""
    if not path or "\0" in path or "\\" in path or path.startswith("/"):
        return True
    return len(path) >= 2 and path[1] == ":" and path[0].isalpha()


def normalize_member_path(path: str) -> str | None:
    """Return ``path`` normalised, or ``None`` if it could escape the root."""
    if _is_rooted_or_odd(path):
        return None
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def _resolve_inside(base: list[str], target: str) -> bool:
    """Return whether ``target`` relative to ``base`` stays inside the root."""
    if _is_rooted_or_odd(target):
        return False
    stack = list(base)
    for part in target.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                return False
            stack.pop()
        else:
            stack.append(part)
    return True


def parse_entries(records: Iterable[Mapping[str, Any]]) -> tuple[ManifestEntry, ...]:
    """Build entries from mappings with ``path`` and optional ``size``/``kind``/``link_target``."""
    allowed = {"path", "size", "kind", "link_target"}
    entries = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TarManifestError(f"record {index} must be a mapping")
        unknown = sorted(set(record) - allowed, key=str)
        if unknown:
            raise TarManifestError(f"record {index} has unknown keys: {unknown}")
        if "path" not in record:
            raise TarManifestError(f"record {index} is missing 'path'")
        entries.append(ManifestEntry(**record))
    return tuple(entries)


def validate_manifest(
    entries: Iterable[ManifestEntry], policy: ManifestPolicy | None = None
) -> ManifestReport:
    """Check ``entries`` against ``policy`` and return a deterministic report."""
    policy = ManifestPolicy() if policy is None else policy
    if not isinstance(policy, ManifestPolicy):
        raise TarManifestError("policy must be a ManifestPolicy")
    entries = tuple(entries)
    violations: list[Violation] = []
    seen: set[str] = set()
    total = 0

    for entry in entries:
        if not isinstance(entry, ManifestEntry):
            raise TarManifestError(f"entries must be ManifestEntry, got {type(entry).__name__}")
        total += entry.size
        normalized = normalize_member_path(entry.path)
        if normalized is None:
            violations.append(Violation(entry.path, "unsafe_path", "path escapes the root"))
            continue

        if normalized in seen:
            violations.append(Violation(normalized, "duplicate", "path appears more than once"))
        seen.add(normalized)

        if policy.max_member_bytes is not None and entry.size > policy.max_member_bytes:
            violations.append(
                Violation(
                    normalized,
                    "member_too_large",
                    f"{entry.size} bytes exceeds {policy.max_member_bytes}",
                )
            )

        if entry.kind == "symlink" and not policy.allow_symlinks:
            violations.append(Violation(normalized, "symlink", "symlinks are not allowed"))
        elif entry.kind in LINK_KINDS:
            # Symlinks resolve from their own directory, hardlinks from the root.
            base = normalized.split("/")[:-1] if entry.kind == "symlink" else []
            if not _resolve_inside(base, entry.link_target or ""):
                violations.append(
                    Violation(normalized, "link_escape", f"target {entry.link_target!r} escapes the root")
                )

    if policy.max_total_bytes is not None and total > policy.max_total_bytes:
        violations.append(
            Violation(ARCHIVE_PATH, "total_too_large", f"{total} bytes exceeds {policy.max_total_bytes}")
        )
    if policy.max_members is not None and len(entries) > policy.max_members:
        violations.append(
            Violation(ARCHIVE_PATH, "too_many_members", f"{len(entries)} members exceeds {policy.max_members}")
        )

    violations.sort(key=lambda v: (v.path, v.code, v.detail))
    return ManifestReport(member_count=len(entries), total_bytes=total, violations=tuple(violations))
