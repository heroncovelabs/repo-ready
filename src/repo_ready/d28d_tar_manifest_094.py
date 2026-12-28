"""Validate archive member path lists before extraction (variant d28d-094).

A manifest is a sequence of member records, each describing one archive entry
by ``path``, ``size``, ``kind`` (``"file"``, ``"dir"`` or ``"symlink"``) and,
for symlinks, ``target``.  :func:`validate_manifest` checks the records against
a :class:`ManifestPolicy` and returns a :class:`ManifestReport` listing every
problem found:

* ``absolute``: the path is absolute (``/etc/passwd``, ``C:/x``, ``\\\\host``).
* ``traversal``: the path contains a ``..`` component.
* ``symlink``: the member is a symlink and the policy forbids symlinks.
* ``symlink_escape``: an allowed symlink points outside the archive root.
* ``member_too_large``: a member is larger than ``max_member_bytes``.
* ``total_too_large``: the running size total first exceeds ``max_total_bytes``
  at this member.
* ``too_many_members``: the member count exceeds ``max_members`` (reported once,
  on the first member past the limit).
* ``duplicate``: the normalized path was already used by an earlier member.

Backslashes are treated as path separators so Windows-style traversal is caught.
Structurally malformed records (wrong types, empty paths, NUL bytes, negative
sizes, unknown kinds) raise :class:`ManifestError` instead of being reported.

Output is deterministic: members are sorted by normalized path (ties keep input
order) and violations by ``(path, code)``.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "KINDS",
    "ManifestError",
    "ManifestPolicy",
    "ManifestReport",
    "MemberRecord",
    "Violation",
    "normalize_member_path",
    "parse_member",
    "validate_manifest",
]

KINDS = frozenset({"file", "dir", "symlink"})

_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class ManifestError(ValueError):
    """Raised when a record or policy is structurally invalid."""


@dataclass(frozen=True)
class MemberRecord:
    """One archive entry as listed in a manifest."""

    path: str
    size: int = 0
    kind: str = "file"
    target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ManifestError("member path must be a non-empty string")
        if "\x00" in self.path:
            raise ManifestError(f"member path contains NUL byte: {self.path!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ManifestError(f"size of {self.path!r} must be an int")
        if self.size < 0:
            raise ManifestError(f"size of {self.path!r} must be >= 0")
        if not isinstance(self.kind, str) or self.kind not in KINDS:
            raise ManifestError(f"kind of {self.path!r} must be one of {sorted(KINDS)}")
        if self.kind == "symlink":
            if not isinstance(self.target, str) or not self.target:
                raise ManifestError(f"symlink {self.path!r} needs a non-empty target")
            if "\x00" in self.target:
                raise ManifestError(f"symlink target of {self.path!r} contains NUL byte")
        elif self.target is not None:
            raise ManifestError(f"only symlinks may have a target: {self.path!r}")


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by :func:`validate_manifest`; ``None`` disables a limit."""

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        for name in ("max_member_bytes", "max_total_bytes", "max_members"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ManifestError(f"{name} must be a non-negative int or None")
        if not isinstance(self.allow_symlinks, bool):
            raise ManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True)
class Violation:
    """A single policy violation for the member at ``path`` (original spelling)."""

    path: str
    code: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Result of :func:`validate_manifest`."""

    members: tuple[MemberRecord, ...]
    violations: tuple[Violation, ...]
    total_bytes: int

    @property
    def ok(self) -> bool:
        return not self.violations


def _split(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]


def _is_absolute(path: str) -> bool:
    unified = path.replace("\\", "/")
    return unified.startswith("/") or bool(_DRIVE_RE.match(unified))


def normalize_member_path(path: str) -> str:
    """Return ``path`` with separators unified and empty/``.`` parts removed.

    ``..`` components are kept so callers can still detect traversal; an
    archive-root path such as ``./`` normalizes to ``"."``.
    """
    return "/".join(_split(path)) or "."


def _symlink_escapes(member_path: str, target: str) -> bool:
    if _is_absolute(target):
        return True
    depth = len(_split(member_path)) - 1  # the link lives in its parent directory
    for part in _split(target):
        depth += -1 if part == ".." else 1
        if depth < 0:
            return True
    return False


def parse_member(record: Mapping[str, object] | MemberRecord) -> MemberRecord:
    """Build a :class:`MemberRecord` from a mapping, rejecting unknown keys."""
    if isinstance(record, MemberRecord):
        return record
    if not isinstance(record, Mapping):
        raise ManifestError(f"member record must be a mapping, got {type(record).__name__}")
    unknown = set(record) - {"path", "size", "kind", "target"}
    if unknown:
        raise ManifestError(f"unknown member fields: {sorted(map(str, unknown))}")
    if "path" not in record:
        raise ManifestError("member record is missing 'path'")
    return MemberRecord(
        path=record["path"],  # type: ignore[arg-type]
        size=record.get("size", 0),  # type: ignore[arg-type]
        kind=record.get("kind", "file"),  # type: ignore[arg-type]
        target=record.get("target"),  # type: ignore[arg-type]
    )


def validate_manifest(
    records: Iterable[Mapping[str, object] | MemberRecord],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check ``records`` against ``policy`` (default: no size limits, no symlinks)."""
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of member records")
    policy = ManifestPolicy() if policy is None else policy
    if not isinstance(policy, ManifestPolicy):
        raise ManifestError("policy must be a ManifestPolicy")

    members = [parse_member(record) for record in records]
    violations: list[Violation] = []
    seen: set[str] = set()
    total = 0
    total_reported = False

    for index, member in enumerate(members):
        path = member.path
        normalized = normalize_member_path(path)

        if _is_absolute(path):
            violations.append(Violation(path, "absolute", "absolute member path"))
        if ".." in _split(path):
            violations.append(Violation(path, "traversal", "path contains '..'"))

        if member.kind == "symlink":
            if not policy.allow_symlinks:
                violations.append(Violation(path, "symlink", f"symlink to {member.target!r}"))
            elif _symlink_escapes(path, member.target or ""):
                violations.append(
                    Violation(path, "symlink_escape", f"target {member.target!r} leaves archive root")
                )

        if policy.max_member_bytes is not None and member.size > policy.max_member_bytes:
            violations.append(
                Violation(
                    path,
                    "member_too_large",
                    f"{member.size} bytes exceeds limit of {policy.max_member_bytes}",
                )
            )

        total += member.size
        if (
            not total_reported
            and policy.max_total_bytes is not None
            and total > policy.max_total_bytes
        ):
            total_reported = True
            violations.append(
                Violation(
                    path,
                    "total_too_large",
                    f"running total {total} exceeds limit of {policy.max_total_bytes}",
                )
            )

        if policy.max_members is not None and index == policy.max_members:
            violations.append(
                Violation(path, "too_many_members", f"more than {policy.max_members} members")
            )

        if normalized in seen:
            violations.append(Violation(path, "duplicate", f"duplicate of {normalized!r}"))
        seen.add(normalized)

    order = sorted(range(len(members)), key=lambda i: (normalize_member_path(members[i].path), i))
    return ManifestReport(
        members=tuple(members[i] for i in order),
        violations=tuple(sorted(violations, key=lambda v: (v.path, v.code))),
        total_bytes=total,
    )
