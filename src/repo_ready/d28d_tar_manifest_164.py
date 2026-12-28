"""Validate archive member path lists before anything is extracted.

``validate_manifest`` takes plain member records (mappings with ``path``,
``size``, optional ``kind`` and ``target``) and reports, without touching the
filesystem:

- paths that would escape the extraction root (absolute paths, drive letters,
  backslashes, ``..`` components, NUL bytes);
- symbolic links (rejected unless the policy allows them) and link targets
  that resolve outside the archive root;
- members larger than the per-member budget, a total size over the archive
  budget, and more members than allowed;
- duplicate entries, compared after normalising ``.`` components, repeated
  slashes and trailing slashes.

Malformed records raise ``TarManifestError``; policy problems are returned as
``Violation`` values.  Entries and violations are sorted so the same input
always yields an identical ``ManifestReport``.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

KINDS = ("file", "dir", "symlink", "hardlink")
LINK_KINDS = ("symlink", "hardlink")

_RECORD_KEYS = frozenset({"path", "size", "kind", "target"})
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class TarManifestError(ValueError):
    """Raised when a member record or policy is malformed."""


@dataclass(frozen=True)
class ManifestPolicy:
    """Budgets and switches applied by ``validate_manifest``.

    ``None`` disables the corresponding budget.
    """

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        for name in ("max_member_bytes", "max_total_bytes", "max_members"):
            value = getattr(self, name)
            if value is not None and not _is_non_negative_int(value):
                raise TarManifestError(f"{name} must be a non-negative integer or None")
        if not isinstance(self.allow_symlinks, bool):
            raise TarManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member with its path normalised."""

    path: str
    size: int
    kind: str = "file"
    target: str | None = None


@dataclass(frozen=True, order=True)
class Violation:
    """A policy problem; ``path`` is empty for archive-wide violations."""

    path: str
    code: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of ``validate_manifest``."""

    entries: tuple[ManifestEntry, ...]
    violations: tuple[Violation, ...]
    total_bytes: int

    @property
    def ok(self) -> bool:
        return not self.violations


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def normalize_path(path: str) -> str:
    """Collapse ``.`` components, repeated and trailing slashes.

    ``..`` components and leading slashes are kept so that traversal remains
    detectable by ``path_problem``.
    """
    if not isinstance(path, str):
        raise TarManifestError("path must be a string")
    prefix = "/" if path.startswith("/") else ""
    parts = [part for part in path.split("/") if part not in ("", ".")]
    return prefix + "/".join(parts)


def path_problem(path: str) -> str | None:
    """Return why ``path`` is unsafe to extract, or ``None`` if it is safe."""
    if "\x00" in path:
        return "contains a NUL byte"
    if "\\" in path:
        return "contains a backslash"
    if path.startswith("/"):
        return "is absolute"
    if _DRIVE_RE.match(path):
        return "has a drive letter"
    if ".." in path.split("/"):
        return "contains a '..' component"
    return None


def parse_entry(record: Mapping[str, Any]) -> ManifestEntry:
    """Validate one raw member record and return it as a ``ManifestEntry``."""
    if not isinstance(record, Mapping):
        raise TarManifestError("member record must be a mapping")
    unknown = sorted(str(key) for key in set(record) - _RECORD_KEYS)
    if unknown:
        raise TarManifestError(f"unknown member field(s): {', '.join(unknown)}")
    if "path" not in record or "size" not in record:
        raise TarManifestError("member record requires 'path' and 'size'")

    raw_path = record["path"]
    if not isinstance(raw_path, str):
        raise TarManifestError("member path must be a string")
    path = normalize_path(raw_path)
    if not path:
        raise TarManifestError("member path must not be empty")

    size = record["size"]
    if not _is_non_negative_int(size):
        raise TarManifestError(f"member {path!r} size must be a non-negative integer")

    kind = record.get("kind", "file")
    if kind not in KINDS:
        raise TarManifestError(f"member {path!r} kind must be one of {', '.join(KINDS)}")
    if kind != "file" and size != 0:
        raise TarManifestError(f"member {path!r} of kind {kind} must have size 0")

    target = record.get("target")
    if kind in LINK_KINDS:
        if not isinstance(target, str) or not target:
            raise TarManifestError(f"member {path!r} of kind {kind} requires a target")
    elif target is not None:
        raise TarManifestError(f"member {path!r} of kind {kind} must not have a target")

    return ManifestEntry(path=path, size=size, kind=kind, target=target)


def _link_problem(entry: ManifestEntry) -> str | None:
    target = entry.target or ""
    if entry.kind == "hardlink":
        problem = path_problem(normalize_path(target))
        return None if problem is None else f"hardlink target {problem}"
    if "\x00" in target or "\\" in target:
        return "symlink target contains a NUL byte or backslash"
    if target.startswith("/") or _DRIVE_RE.match(target):
        return "symlink target is absolute"
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(entry.path), target))
    if resolved == ".." or resolved.startswith("../"):
        return "symlink target escapes the archive root"
    return None


def validate_manifest(
    records: Iterable[Mapping[str, Any]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check member records against ``policy`` and return a sorted report."""
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise TarManifestError("policy must be a ManifestPolicy")
    if isinstance(records, (str, bytes, Mapping)):
        raise TarManifestError("records must be an iterable of member records")

    entries = [parse_entry(record) for record in records]
    violations: set[Violation] = set()
    seen: set[str] = set()
    total = 0

    for entry in entries:
        total += entry.size
        problem = path_problem(entry.path)
        if problem is not None:
            violations.add(Violation(entry.path, "traversal", f"path {problem}"))
        if entry.path in seen:
            violations.add(Violation(entry.path, "duplicate", "path appears more than once"))
        seen.add(entry.path)
        if entry.kind == "symlink" and not policy.allow_symlinks:
            violations.add(Violation(entry.path, "symlink", "symlinks are not allowed"))
        if entry.kind in LINK_KINDS:
            link_problem = _link_problem(entry)
            if link_problem is not None:
                violations.add(Violation(entry.path, "link_escape", link_problem))
        if policy.max_member_bytes is not None and entry.size > policy.max_member_bytes:
            violations.add(
                Violation(
                    entry.path,
                    "member_too_large",
                    f"{entry.size} bytes exceeds limit of {policy.max_member_bytes}",
                )
            )

    if policy.max_total_bytes is not None and total > policy.max_total_bytes:
        violations.add(
            Violation("", "total_too_large", f"{total} bytes exceeds limit of {policy.max_total_bytes}")
        )
    if policy.max_members is not None and len(entries) > policy.max_members:
        violations.add(
            Violation("", "too_many_members", f"{len(entries)} members exceeds limit of {policy.max_members}")
        )

    return ManifestReport(
        entries=tuple(sorted(entries, key=lambda entry: (entry.path, entry.kind, entry.size, entry.target or ""))),
        violations=tuple(sorted(violations)),
        total_bytes=total,
    )
