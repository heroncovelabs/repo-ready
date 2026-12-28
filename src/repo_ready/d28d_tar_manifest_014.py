"""Validate archive member path lists before extraction (variant d28d-014).

A manifest is a sequence of :class:`ManifestEntry` records describing the
members of a tar archive: the member name, its size, its kind and, for links,
the link target.  :func:`validate_manifest` checks the list against a
:class:`ManifestPolicy` and returns a :class:`ManifestReport` listing every
problem found:

* absolute names and names whose ``..`` segments escape the archive root;
* symbolic links (rejected unless the policy allows them) and link targets
  that resolve outside the archive root;
* members larger than the per-member budget, a total size over the archive
  budget, and more members than allowed;
* duplicate names, compared after normalisation (``a/./b`` equals ``a/b``).

Backslashes are treated as path separators so that names which are only safe
on POSIX extractors are still caught.  Malformed records and policies (wrong
types, negative sizes, empty names, NUL bytes, links without targets) raise
:class:`ManifestError` instead of being reported, because they indicate a
broken caller rather than a hostile archive.  Issues are sorted by member
name and code so reports are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

FILE = "file"
DIRECTORY = "dir"
SYMLINK = "symlink"
HARDLINK = "hardlink"
KINDS = frozenset({FILE, DIRECTORY, SYMLINK, HARDLINK})
_LINK_KINDS = frozenset({SYMLINK, HARDLINK})

ABSOLUTE = "absolute"
TRAVERSAL = "traversal"
SYMLINK_FORBIDDEN = "symlink"
LINK_ESCAPE = "link_escape"
DUPLICATE = "duplicate"
MEMBER_TOO_LARGE = "member_too_large"
TOTAL_TOO_LARGE = "total_too_large"
TOO_MANY_MEMBERS = "too_many_members"

# Archive-wide issues are not tied to a member; they carry this name.
ARCHIVE = ""


class ManifestError(ValueError):
    """Raised for malformed manifest records or policies."""


class UnsafeManifestError(ManifestError):
    """Raised by :func:`assert_safe_manifest` when a manifest has issues."""

    def __init__(self, report: ManifestReport) -> None:
        self.report = report
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues)
        super().__init__(f"unsafe manifest ({len(report.issues)} issue(s)): {details}")


def _check_size(value: object, field: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ManifestError(f"{field} must be non-negative, got {value}")


def _check_path_text(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise ManifestError(f"{field} must be a str, got {type(value).__name__}")
    if not value:
        raise ManifestError(f"{field} must not be empty")
    if "\x00" in value:
        raise ManifestError(f"{field} must not contain NUL bytes: {value!r}")


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member: ``name``, ``size`` in bytes, ``kind`` and link target."""

    name: str
    size: int = 0
    kind: str = FILE
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_path_text(self.name, "name")
        _check_size(self.size, "size")
        if self.kind not in KINDS:
            raise ManifestError(f"kind must be one of {sorted(KINDS)}, got {self.kind!r}")
        if self.kind in _LINK_KINDS:
            _check_path_text(self.link_target, "link_target")
        elif self.link_target is not None:
            raise ManifestError(f"link_target is only valid for links, not {self.kind!r}")

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> ManifestEntry:
        """Build an entry from a mapping with ``name`` and optional other fields."""
        if not isinstance(record, Mapping):
            raise ManifestError(f"record must be a mapping, got {type(record).__name__}")
        unknown = set(record) - {"name", "size", "kind", "link_target"}
        if unknown:
            raise ManifestError(f"record has unknown fields: {sorted(map(str, unknown))}")
        if "name" not in record:
            raise ManifestError("record is missing 'name'")
        return cls(**record)


@dataclass(frozen=True)
class ManifestPolicy:
    """Budgets and switches applied by :func:`validate_manifest`.

    ``None`` disables a budget.  Budgets are inclusive: a member exactly
    ``max_member_size`` bytes long is accepted.
    """

    max_total_size: int | None = None
    max_member_size: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        _check_size(self.max_total_size, "max_total_size", optional=True)
        _check_size(self.max_member_size, "max_member_size", optional=True)
        _check_size(self.max_members, "max_members", optional=True)
        if not isinstance(self.allow_symlinks, bool):
            raise ManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True, order=True)
class ManifestIssue:
    """A problem with member ``name`` (``ARCHIVE`` for archive-wide issues)."""

    name: str
    code: str
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of :func:`validate_manifest`."""

    issues: tuple[ManifestIssue, ...]
    member_count: int
    total_size: int

    @property
    def ok(self) -> bool:
        return not self.issues


def _segments(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]


def _is_absolute(path: str) -> bool:
    unified = path.replace("\\", "/")
    has_drive = len(unified) >= 2 and unified[1] == ":" and unified[0].isalpha()
    return unified.startswith("/") or has_drive


def _resolve(base: list[str], path: str) -> list[str] | None:
    """Join ``path`` onto ``base`` segments; ``None`` if it escapes the root."""
    resolved = list(base)
    for part in _segments(path):
        if part == "..":
            if not resolved:
                return None
            resolved.pop()
        else:
            resolved.append(part)
    return resolved


def normalize_member_name(name: str) -> str:
    """Return the root-relative normal form of a safe member name.

    Raises :class:`ManifestError` if the name is absolute or escapes the root.
    """
    _check_path_text(name, "name")
    if _is_absolute(name):
        raise ManifestError(f"member name is absolute: {name!r}")
    resolved = _resolve([], name)
    if resolved is None:
        raise ManifestError(f"member name escapes the archive root: {name!r}")
    return "/".join(resolved)


def _coerce(entry: ManifestEntry | Mapping[str, Any]) -> ManifestEntry:
    if isinstance(entry, ManifestEntry):
        return entry
    return ManifestEntry.from_mapping(entry)


def _entry_issues(
    entry: ManifestEntry, policy: ManifestPolicy, seen: set[str]
) -> list[ManifestIssue]:
    name = entry.name
    issues: list[ManifestIssue] = []
    resolved: list[str] | None = None
    if _is_absolute(name):
        issues.append(ManifestIssue(name, ABSOLUTE, f"{name!r} is an absolute path"))
    else:
        resolved = _resolve([], name)
        if resolved is None:
            issues.append(ManifestIssue(name, TRAVERSAL, f"{name!r} escapes the archive root"))

    if resolved is not None:
        key = "/".join(resolved)
        if key in seen:
            issues.append(ManifestIssue(name, DUPLICATE, f"{name!r} duplicates {key!r}"))
        seen.add(key)

    if entry.kind == SYMLINK and not policy.allow_symlinks:
        issues.append(ManifestIssue(name, SYMLINK_FORBIDDEN, f"{name!r} is a symbolic link"))
    elif entry.kind in _LINK_KINDS and entry.link_target is not None:
        target = entry.link_target
        # Symlinks resolve from the link's directory, hardlinks from the root.
        base = resolved[:-1] if entry.kind == SYMLINK and resolved else []
        if _is_absolute(target) or _resolve(base, target) is None:
            issues.append(
                ManifestIssue(name, LINK_ESCAPE, f"{name!r} links outside the root: {target!r}")
            )

    if policy.max_member_size is not None and entry.size > policy.max_member_size:
        issues.append(
            ManifestIssue(
                name,
                MEMBER_TOO_LARGE,
                f"{name!r} is {entry.size} bytes, limit {policy.max_member_size}",
            )
        )
    return issues


def validate_manifest(
    entries: Iterable[ManifestEntry | Mapping[str, Any]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check ``entries`` against ``policy`` and report every issue found.

    Entries may be :class:`ManifestEntry` objects or mappings accepted by
    :meth:`ManifestEntry.from_mapping`.  An empty manifest is valid.
    """
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise ManifestError(f"policy must be a ManifestPolicy, got {type(policy).__name__}")
    if isinstance(entries, (str, bytes, Mapping)):
        raise ManifestError("entries must be an iterable of records, not a single value")

    members = [_coerce(entry) for entry in entries]
    seen: set[str] = set()
    issues: list[ManifestIssue] = []
    for entry in members:
        issues.extend(_entry_issues(entry, policy, seen))

    total_size = sum(entry.size for entry in members)
    if policy.max_total_size is not None and total_size > policy.max_total_size:
        issues.append(
            ManifestIssue(
                ARCHIVE,
                TOTAL_TOO_LARGE,
                f"total size {total_size} bytes exceeds limit {policy.max_total_size}",
            )
        )
    if policy.max_members is not None and len(members) > policy.max_members:
        issues.append(
            ManifestIssue(
                ARCHIVE,
                TOO_MANY_MEMBERS,
                f"{len(members)} members exceeds limit {policy.max_members}",
            )
        )
    return ManifestReport(
        issues=tuple(sorted(issues)), member_count=len(members), total_size=total_size
    )


def assert_safe_manifest(
    entries: Iterable[ManifestEntry | Mapping[str, Any]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Like :func:`validate_manifest` but raise :class:`UnsafeManifestError` on issues."""
    report = validate_manifest(entries, policy)
    if not report.ok:
        raise UnsafeManifestError(report)
    return report
