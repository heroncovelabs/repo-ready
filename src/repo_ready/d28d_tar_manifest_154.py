"""Validate archive member path lists before extraction (variant d28d-154).

A manifest is a sequence of :class:`MemberRecord` values describing the
members of a tar-like archive.  :func:`validate_manifest` checks them against
a :class:`ManifestPolicy` and returns a :class:`ManifestReport` listing every
:class:`Violation` it found:

* ``absolute-path`` / ``path-traversal``: the member name is absolute or its
  ``..`` segments climb above the archive root.
* ``link-not-allowed``: a symlink or hardlink appears while the policy
  forbids links.
* ``link-escape``: an allowed link points outside the archive root.
  Symlink targets resolve relative to the member's directory; hardlink
  targets resolve relative to the archive root, as tar does.
* ``duplicate-member``: two records normalize to the same path.
* ``member-too-large``, ``total-too-large``, ``too-many-members``: the
  configured size and count budgets are exceeded.

Records that are structurally malformed (wrong types, empty names, NUL
bytes, negative sizes) raise :class:`ManifestError` instead of being reported,
because they indicate a broken caller rather than a hostile archive.
Violations are sorted by ``(path, code, detail)`` so their order does not
depend on the order of the input records.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

FILE = "file"
DIRECTORY = "dir"
SYMLINK = "symlink"
HARDLINK = "hardlink"
KINDS = frozenset({FILE, DIRECTORY, SYMLINK, HARDLINK})
_LINK_KINDS = frozenset({SYMLINK, HARDLINK})
_DRIVE = re.compile(r"^[A-Za-z]:")
_ROOT = "."


class ManifestError(ValueError):
    """Raised for malformed records, policies or path strings."""


class UnsafePathError(ManifestError):
    """Raised by :func:`normalize_member_path` for paths outside the root."""

    def __init__(self, code: str, path: str, detail: str) -> None:
        self.code = code
        self.path = path
        self.detail = detail
        super().__init__(f"{path!r}: {detail}")


def _check_count(name: str, value: object, *, optional: bool) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestError(f"{name} must be a non-negative integer, got {value!r}")


def _check_name(field: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{field} must be a non-empty string, got {value!r}")
    if "\x00" in value:
        raise ManifestError(f"{field} must not contain NUL bytes: {value!r}")
    return value


def _resolve(path: str, base: tuple[str, ...] = ()) -> str:
    """Resolve ``path`` against ``base`` segments, raising if it escapes."""
    unified = path.replace("\\", "/")
    if unified.startswith("/") or _DRIVE.match(unified):
        raise UnsafePathError("absolute-path", path, "absolute paths are not allowed")
    stack = list(base)
    for segment in unified.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not stack:
                raise UnsafePathError(
                    "path-traversal", path, "'..' escapes the archive root"
                )
            stack.pop()
        else:
            stack.append(segment)
    return "/".join(stack) or _ROOT


def normalize_member_path(name: str) -> str:
    """Return ``name`` as a normalized POSIX path relative to the archive root.

    Backslashes are treated as separators, ``.`` and empty segments are
    dropped and ``..`` is resolved.  ``"."`` denotes the root itself.  Raises
    :class:`UnsafePathError` for absolute or escaping paths and
    :class:`ManifestError` for non-string, empty or NUL-containing input.
    """
    return _resolve(_check_name("name", name))


@dataclass(frozen=True)
class MemberRecord:
    """One archive member: its stored name, kind, size and optional link target."""

    name: str
    size: int = 0
    kind: str = FILE
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        _check_count("size", self.size, optional=False)
        if self.kind not in KINDS:
            raise ManifestError(
                f"kind must be one of {sorted(KINDS)}, got {self.kind!r}"
            )
        if self.kind in _LINK_KINDS:
            _check_name("link_target", self.link_target)
        elif self.link_target is not None:
            raise ManifestError(
                f"{self.kind} member {self.name!r} cannot have a link_target"
            )
        if self.kind != FILE and self.size != 0:
            raise ManifestError(f"{self.kind} member {self.name!r} must have size 0")

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> MemberRecord:
        """Build a record from a mapping with ``name`` and optional fields."""
        if not isinstance(record, Mapping):
            raise ManifestError(f"record must be a mapping, got {type(record).__name__}")
        unknown = set(record) - {"name", "size", "kind", "link_target"}
        if unknown:
            raise ManifestError(f"unknown record fields: {sorted(map(str, unknown))}")
        if "name" not in record:
            raise ManifestError("record is missing required field 'name'")
        return cls(**record)


@dataclass(frozen=True)
class ManifestPolicy:
    """Budgets and link rules; ``None`` disables the corresponding limit."""

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    max_members: int | None = None
    allow_links: bool = False

    def __post_init__(self) -> None:
        _check_count("max_member_bytes", self.max_member_bytes, optional=True)
        _check_count("max_total_bytes", self.max_total_bytes, optional=True)
        _check_count("max_members", self.max_members, optional=True)
        if not isinstance(self.allow_links, bool):
            raise ManifestError(f"allow_links must be a bool, got {self.allow_links!r}")


@dataclass(frozen=True, order=True)
class Violation:
    """A single policy failure; ``path`` is ``""`` for archive-wide budgets."""

    path: str
    code: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Result of :func:`validate_manifest`.

    ``members`` holds the sorted, de-duplicated normalized paths of members
    whose names are safe; ``total_bytes`` sums the sizes of all records.
    """

    members: tuple[str, ...]
    total_bytes: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _link_violation(record: MemberRecord, normalized: str) -> Violation | None:
    base: tuple[str, ...] = ()
    if record.kind == SYMLINK:
        base = tuple(normalized.split("/")[:-1]) if normalized != _ROOT else ()
    try:
        _resolve(record.link_target or "", base)
    except UnsafePathError as exc:
        return Violation(normalized, "link-escape", f"link target {exc.detail}")
    return None


def validate_manifest(
    records: Iterable[MemberRecord], policy: ManifestPolicy | None = None
) -> ManifestReport:
    """Check ``records`` against ``policy`` (default: no budgets, no links)."""
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise ManifestError(f"policy must be a ManifestPolicy, got {type(policy).__name__}")
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of MemberRecord")
    records = tuple(records)
    for record in records:
        if not isinstance(record, MemberRecord):
            raise ManifestError(f"expected MemberRecord, got {type(record).__name__}")

    violations: list[Violation] = []
    seen: set[str] = set()
    total = 0
    for record in records:
        total += record.size
        try:
            normalized = normalize_member_path(record.name)
        except UnsafePathError as exc:
            violations.append(Violation(record.name, exc.code, exc.detail))
            continue
        if normalized in seen:
            violations.append(
                Violation(normalized, "duplicate-member", f"duplicate entry {record.name!r}")
            )
        seen.add(normalized)
        if record.kind in _LINK_KINDS:
            if not policy.allow_links:
                detail = f"{record.kind} members are not allowed"
                violations.append(Violation(normalized, "link-not-allowed", detail))
            else:
                link_violation = _link_violation(record, normalized)
                if link_violation is not None:
                    violations.append(link_violation)
        if policy.max_member_bytes is not None and record.size > policy.max_member_bytes:
            violations.append(
                Violation(
                    normalized,
                    "member-too-large",
                    f"{record.size} bytes exceeds limit of {policy.max_member_bytes}",
                )
            )

    if policy.max_total_bytes is not None and total > policy.max_total_bytes:
        detail = f"{total} bytes exceeds limit of {policy.max_total_bytes}"
        violations.append(Violation("", "total-too-large", detail))
    if policy.max_members is not None and len(records) > policy.max_members:
        detail = f"{len(records)} members exceeds limit of {policy.max_members}"
        violations.append(Violation("", "too-many-members", detail))
    return ManifestReport(tuple(sorted(seen)), total, tuple(sorted(violations)))
