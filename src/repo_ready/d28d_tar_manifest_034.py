"""Validate archive member listings before anything is extracted (variant d28d-034).

A :class:`MemberRecord` describes one archive member: its path, size in bytes,
kind (``"file"``, ``"dir"``, ``"symlink"`` or ``"hardlink"``) and, for links,
the link target.  :func:`validate_manifest` checks a sequence of records
against a :class:`ManifestPolicy` and returns a :class:`ManifestReport` whose
violations are sorted, so the same input always yields the same report.

Checks performed:

* ``absolute_path`` - the path starts at a root (``/x``, ``\\x``, ``C:/x``).
* ``path_traversal`` - the path contains a ``..`` segment.
* ``empty_path`` - the path has no segments once ``.`` and slashes are removed.
* ``symlink`` / ``hardlink`` - a link member while links are not allowed.
* ``link_escape`` - an allowed link whose target resolves outside the archive.
* ``duplicate`` - a member whose normalized path was already listed.
* ``member_too_large`` - a member larger than ``max_member_size``.
* ``total_size_exceeded`` - the sum of sizes is above ``max_total_size``.
* ``too_many_members`` - more records than ``max_members``.

Backslashes are treated as path separators.  Malformed records or policies
(wrong types, negative sizes, unknown kinds, NUL bytes) raise
:class:`ManifestError` instead of producing violations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

KINDS = frozenset({"file", "dir", "symlink", "hardlink"})
LINK_KINDS = frozenset({"symlink", "hardlink"})
_DRIVE = re.compile(r"^[A-Za-z]:")
_RECORD_KEYS = frozenset({"path", "size", "kind", "link_target"})


class ManifestError(ValueError):
    """Raised for malformed records, policies or arguments."""


def _check_size(name: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ManifestError(f"{name} must be non-negative, got {value}")


def _check_path_text(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string, got {value!r}")
    if "\x00" in value:
        raise ManifestError(f"{name} must not contain NUL bytes: {value!r}")


@dataclass(frozen=True)
class MemberRecord:
    """One archive member as listed in the manifest."""

    path: str
    size: int = 0
    kind: str = "file"
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_path_text("path", self.path)
        _check_size("size", self.size)
        if self.kind not in KINDS:
            raise ManifestError(
                f"kind must be one of {sorted(KINDS)}, got {self.kind!r}"
            )
        if self.kind in LINK_KINDS:
            if self.link_target is None:
                raise ManifestError(f"{self.kind} {self.path!r} needs a link_target")
            _check_path_text("link_target", self.link_target)
            if not self.link_target:
                raise ManifestError(f"{self.kind} {self.path!r} has an empty link_target")
        elif self.link_target is not None:
            raise ManifestError(
                f"{self.kind} {self.path!r} must not have a link_target"
            )

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> MemberRecord:
        """Build a record from a mapping such as a parsed JSON object."""
        if not isinstance(row, Mapping):
            raise ManifestError(f"record must be a mapping, got {row!r}")
        unknown = set(row) - _RECORD_KEYS
        if unknown:
            raise ManifestError(f"record has unknown keys: {sorted(map(str, unknown))}")
        if "path" not in row:
            raise ManifestError("record is missing 'path'")
        return cls(
            path=row["path"],
            size=row.get("size", 0),
            kind=row.get("kind", "file"),
            link_target=row.get("link_target"),
        )


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by :func:`validate_manifest`; ``None`` means unlimited."""

    max_member_size: int | None = None
    max_total_size: int | None = None
    max_members: int | None = None
    allow_symlinks: bool = False
    allow_hardlinks: bool = False

    def __post_init__(self) -> None:
        _check_size("max_member_size", self.max_member_size, optional=True)
        _check_size("max_total_size", self.max_total_size, optional=True)
        _check_size("max_members", self.max_members, optional=True)
        for name in ("allow_symlinks", "allow_hardlinks"):
            if not isinstance(getattr(self, name), bool):
                raise ManifestError(f"{name} must be a bool")


@dataclass(frozen=True, order=True)
class Violation:
    """A single problem found in the manifest.

    ``path`` is the member path as given, or ``""`` for archive-wide problems.
    """

    path: str
    code: str
    detail: str

    def describe(self) -> str:
        where = self.path if self.path else "<archive>"
        return f"{where}: {self.code}: {self.detail}"


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of :func:`validate_manifest`."""

    member_count: int
    total_size: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations

    def codes(self) -> tuple[str, ...]:
        """Distinct violation codes, sorted."""
        return tuple(sorted({violation.code for violation in self.violations}))


def _is_absolute(path: str) -> bool:
    return path.startswith(("/", "\\")) or bool(_DRIVE.match(path))


def _segments(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]


def normalize_member_path(path: str) -> str:
    """Return ``path`` as a relative POSIX path without ``.`` or empty segments.

    ``..`` segments are kept so callers can still see them; absolute paths are
    returned without their root.  Raises :class:`ManifestError` for non-strings.
    """
    _check_path_text("path", path)
    text = _DRIVE.sub("", path, count=1)
    return "/".join(_segments(text))


def _resolves_inside(base: list[str], target: str) -> bool:
    if _is_absolute(target):
        return False
    stack = list(base)
    for part in _segments(target):
        if part == "..":
            if not stack:
                return False
            stack.pop()
        else:
            stack.append(part)
    return True


def _path_violation(path: str, segments: list[str]) -> Violation | None:
    if _is_absolute(path):
        return Violation(path, "absolute_path", "member path must be relative")
    if ".." in segments:
        return Violation(path, "path_traversal", "member path contains '..'")
    if not segments:
        return Violation(path, "empty_path", "member path has no name")
    return None


def _link_violation(
    record: MemberRecord, segments: list[str], policy: ManifestPolicy
) -> Violation | None:
    allowed = {
        "symlink": policy.allow_symlinks,
        "hardlink": policy.allow_hardlinks,
    }[record.kind]
    if not allowed:
        return Violation(
            record.path, record.kind, f"{record.kind} to {record.link_target!r} not allowed"
        )
    # Symlinks resolve from the member's directory, hardlinks from the root.
    base = segments[:-1] if record.kind == "symlink" else []
    assert record.link_target is not None
    if not _resolves_inside(base, record.link_target):
        return Violation(
            record.path,
            "link_escape",
            f"target {record.link_target!r} resolves outside the archive",
        )
    return None


def validate_manifest(
    records: Iterable[MemberRecord], policy: ManifestPolicy | None = None
) -> ManifestReport:
    """Check ``records`` against ``policy`` and return a sorted report."""
    if policy is None:
        policy = ManifestPolicy()
    if not isinstance(policy, ManifestPolicy):
        raise ManifestError(f"policy must be a ManifestPolicy, got {policy!r}")
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of MemberRecord")
    try:
        members = tuple(records)
    except TypeError:
        raise ManifestError("records must be an iterable of MemberRecord") from None

    violations: list[Violation] = []
    first_seen: dict[str, int] = {}
    total_size = 0
    for index, record in enumerate(members):
        if not isinstance(record, MemberRecord):
            raise ManifestError(f"record #{index} must be a MemberRecord, got {record!r}")
        total_size += record.size
        segments = _segments(record.path)

        path_problem = _path_violation(record.path, segments)
        if path_problem is not None:
            violations.append(path_problem)
        elif record.kind in LINK_KINDS:
            link_problem = _link_violation(record, segments, policy)
            if link_problem is not None:
                violations.append(link_problem)

        key = normalize_member_path(record.path)
        if key in first_seen:
            violations.append(
                Violation(
                    record.path,
                    "duplicate",
                    f"record #{index} repeats {key!r} from record #{first_seen[key]}",
                )
            )
        else:
            first_seen[key] = index

        if policy.max_member_size is not None and record.size > policy.max_member_size:
            violations.append(
                Violation(
                    record.path,
                    "member_too_large",
                    f"{record.size} bytes exceeds limit of {policy.max_member_size}",
                )
            )

    if policy.max_total_size is not None and total_size > policy.max_total_size:
        violations.append(
            Violation(
                "",
                "total_size_exceeded",
                f"{total_size} bytes exceeds limit of {policy.max_total_size}",
            )
        )
    if policy.max_members is not None and len(members) > policy.max_members:
        violations.append(
            Violation(
                "",
                "too_many_members",
                f"{len(members)} members exceeds limit of {policy.max_members}",
            )
        )

    return ManifestReport(
        member_count=len(members),
        total_size=total_size,
        violations=tuple(sorted(violations)),
    )
