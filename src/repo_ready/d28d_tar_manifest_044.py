"""Validate archive member path lists before anything is extracted (variant d28d-044).

``validate_manifest`` takes a sequence of member records -- either
``MemberRecord`` instances or mappings with ``name``, ``size``, and optional
``kind``/``link_target`` keys -- and reports every policy violation:

- ``unsafe_path``: empty, absolute, drive-qualified, backslash-containing,
  NUL-containing, or ``..``-traversing member names;
- ``symlink``: link members when the policy forbids them;
- ``unsafe_link``: allowed links whose target is absolute or escapes the
  archive root;
- ``duplicate``: a name that normalizes to one already seen;
- ``member_too_large``: a member whose size exceeds ``max_member_size``;
- ``total_too_large``: the member whose size first pushes the running total
  over ``max_total_size``;
- ``too_many_members``: more records than ``max_members``.

Malformed records (wrong types, negative sizes, unknown kinds) raise
``ManifestError`` instead of being reported, because they indicate a broken
caller rather than a hostile archive.  Violations are sorted by path, then
code, so identical inputs always produce an identical ``ManifestReport``.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

KINDS = ("file", "dir", "symlink", "hardlink")
LINK_KINDS = ("symlink", "hardlink")

_DRIVE = re.compile(r"^[A-Za-z]:")
_RECORD_KEYS = frozenset({"name", "size", "kind", "link_target"})


class ManifestError(ValueError):
    """Raised when a record or policy is malformed."""


@dataclass(frozen=True)
class MemberRecord:
    """One archive member: its stored name, size in bytes, kind, and link target."""

    name: str
    size: int
    kind: str = "file"
    link_target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ManifestError("member name must be a string")
        _require_non_negative_int(self.size, "member size")
        if self.kind not in KINDS:
            raise ManifestError(f"member kind must be one of {', '.join(KINDS)}")
        if self.kind in LINK_KINDS:
            if not isinstance(self.link_target, str) or not self.link_target:
                raise ManifestError("link members require a non-empty link_target")
        elif self.link_target is not None:
            raise ManifestError("only link members may have a link_target")


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by ``validate_manifest``; ``None`` disables a size or count limit."""

    max_member_size: int | None = None
    max_total_size: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        for field_name in ("max_member_size", "max_total_size", "max_members"):
            value = getattr(self, field_name)
            if value is not None:
                _require_non_negative_int(value, field_name)
        if not isinstance(self.allow_symlinks, bool):
            raise ManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True)
class Violation:
    """One policy violation tied to the member name that caused it."""

    path: str
    code: str
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """Validation outcome: sorted unique safe names, total size, and sorted violations."""

    members: tuple[str, ...]
    total_size: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def parse_record(record: MemberRecord | Mapping[str, object]) -> MemberRecord:
    """Return ``record`` as a ``MemberRecord``, raising ``ManifestError`` if malformed."""
    if isinstance(record, MemberRecord):
        return record
    if not isinstance(record, Mapping):
        raise ManifestError("each record must be a MemberRecord or a mapping")
    unknown = set(record) - _RECORD_KEYS
    if unknown:
        raise ManifestError(f"unknown record keys: {', '.join(sorted(map(str, unknown)))}")
    for key in ("name", "size"):
        if key not in record:
            raise ManifestError(f"record is missing required key {key!r}")
    return MemberRecord(
        name=record["name"],  # type: ignore[arg-type]
        size=record["size"],  # type: ignore[arg-type]
        kind=record.get("kind", "file"),  # type: ignore[arg-type]
        link_target=record.get("link_target"),  # type: ignore[arg-type]
    )


def normalize_name(name: str) -> str | None:
    """Return the canonical relative form of ``name``, or ``None`` if it is unsafe."""
    if not name or "\0" in name or "\\" in name:
        return None
    if name.startswith("/") or _DRIVE.match(name):
        return None
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def validate_manifest(
    records: Sequence[MemberRecord | Mapping[str, object]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check every record against ``policy`` (default: no size limits, no links)."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ManifestError("records must be a sequence")
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise ManifestError("policy must be a ManifestPolicy")
    members = [parse_record(record) for record in records]

    violations: list[Violation] = []
    seen: set[str] = set()
    total = 0
    total_reported = False

    if policy.max_members is not None and len(members) > policy.max_members:
        violations.append(
            Violation("", "too_many_members", f"{len(members)} members exceed limit {policy.max_members}")
        )

    for member in members:
        normalized = normalize_name(member.name)
        if normalized is None:
            violations.append(Violation(member.name, "unsafe_path", "path is absolute or escapes the root"))
            continue
        if normalized in seen:
            violations.append(Violation(member.name, "duplicate", f"duplicates {normalized!r}"))
            continue
        seen.add(normalized)

        if member.kind in LINK_KINDS:
            if member.kind == "symlink" and not policy.allow_symlinks:
                violations.append(Violation(member.name, "symlink", "symlinks are not allowed"))
            elif not _link_stays_inside(normalized, member.kind, member.link_target or ""):
                violations.append(Violation(member.name, "unsafe_link", "link target escapes the root"))

        if policy.max_member_size is not None and member.size > policy.max_member_size:
            violations.append(
                Violation(member.name, "member_too_large", f"{member.size} bytes exceed limit {policy.max_member_size}")
            )
        total += member.size
        if policy.max_total_size is not None and total > policy.max_total_size and not total_reported:
            total_reported = True
            violations.append(
                Violation(member.name, "total_too_large", f"total size exceeds limit {policy.max_total_size}")
            )

    violations.sort(key=lambda v: (v.path, v.code))
    return ManifestReport(members=tuple(sorted(seen)), total_size=total, violations=tuple(violations))


def _link_stays_inside(name: str, kind: str, target: str) -> bool:
    # Symlink targets resolve from the member's directory; hardlink targets from the root.
    base = posixpath.dirname(name) if kind == "symlink" else ""
    if "\\" in target or "\0" in target or target.startswith("/") or _DRIVE.match(target):
        return False
    resolved = posixpath.normpath(posixpath.join(base, target))
    return resolved != ".." and not resolved.startswith("../")


def _require_non_negative_int(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{label} must be an integer")
    if value < 0:
        raise ManifestError(f"{label} must be non-negative")
