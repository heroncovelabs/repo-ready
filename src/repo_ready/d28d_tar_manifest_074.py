"""Validate an archive's member list before anything is extracted (d28d-074).

``validate_manifest`` takes a list or tuple of ``MemberRecord`` objects (or
mappings with the same field names) and never touches the filesystem.  It
reports, as ``Violation`` entries:

- ``absolute_path``: the path starts with a separator or a drive letter;
- ``path_traversal``: the path has a ``..`` segment;
- ``symlink`` / ``hardlink``: link members are never allowed;
- ``duplicate_path``: an earlier member has the same normalised path;
- ``member_too_large``, ``total_too_large``, ``too_many_members``: a budget
  is exceeded (a value equal to its limit is allowed).

Backslashes count as separators, and empty and ``.`` segments are ignored when
paths are compared.  Violations follow input order, then the order above; the
two archive-wide budget violations come last.  Malformed input is not a
violation: it raises ``TarManifestError``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

KINDS = ("file", "dir", "symlink", "hardlink")

_LINK_KINDS = ("symlink", "hardlink")
_REQUIRED_KEYS = ("path", "size")
_KEYS = (*_REQUIRED_KEYS, "kind", "linkname")
_DRIVE = re.compile(r"[A-Za-z]:")


class TarManifestError(ValueError):
    """Raised when a member record, member list or budget is malformed."""


def _check_count(value: object, label: str) -> None:
    if type(value) is not int or value < 0:
        raise TarManifestError(f"{label} must be a non-negative integer")


def _check_text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value or "\0" in value:
        raise TarManifestError(f"{label} must be a non-empty string without NUL")


def _segments(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]


@dataclass(frozen=True)
class MemberRecord:
    """One archive member.

    ``size`` must be 0 unless ``kind`` is ``"file"``.  ``linkname`` is required
    for links and must be empty otherwise.
    """

    path: str
    size: int
    kind: str = "file"
    linkname: str = ""

    def __post_init__(self) -> None:
        _check_text(self.path, "path")
        _check_count(self.size, "size")
        if not isinstance(self.kind, str) or self.kind not in KINDS:
            raise TarManifestError(f"kind must be one of: {', '.join(KINDS)}")
        if self.kind != "file" and self.size:
            raise TarManifestError("size must be 0 for a member that is not a file")
        if self.kind in _LINK_KINDS:
            _check_text(self.linkname, "linkname")
        elif not isinstance(self.linkname, str) or self.linkname:
            raise TarManifestError("linkname must be empty for a member that is not a link")
        # Only a directory may name the archive root or end with a separator.
        if self.kind != "dir" and (
            not _segments(self.path)
            or self.path.replace("\\", "/").endswith(("/", "/."))
        ):
            raise TarManifestError("path of a non-directory member must name an entry")


@dataclass(frozen=True)
class Budget:
    """Inclusive upper limits; sizes are in bytes."""

    max_members: int = 10_000
    max_member_size: int = 100 * 1024 * 1024
    max_total_size: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        _check_count(self.max_members, "max_members")
        _check_count(self.max_member_size, "max_member_size")
        _check_count(self.max_total_size, "max_total_size")


@dataclass(frozen=True)
class Violation:
    """One broken rule; ``index`` and ``path`` are ``None`` if archive-wide."""

    code: str
    index: int | None = None
    path: str | None = None


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of ``validate_manifest``."""

    member_count: int
    total_size: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        """True when no rule is broken."""
        return not self.violations


def _to_record(item: object, index: int) -> MemberRecord:
    if isinstance(item, MemberRecord):
        return item
    if not isinstance(item, Mapping):
        raise TarManifestError(f"member {index}: must be a MemberRecord or a mapping")
    unknown = sorted(repr(key) for key in item if key not in _KEYS)
    if unknown:
        raise TarManifestError(f"member {index}: unknown keys: {', '.join(unknown)}")
    missing = [key for key in _REQUIRED_KEYS if key not in item]
    if missing:
        raise TarManifestError(f"member {index}: missing keys: {', '.join(missing)}")
    try:
        return MemberRecord(**item)
    except TarManifestError as exc:
        raise TarManifestError(f"member {index}: {exc}") from exc


def validate_manifest(
    members: list[MemberRecord | Mapping[str, object]]
    | tuple[MemberRecord | Mapping[str, object], ...],
    budget: Budget | None = None,
) -> ManifestReport:
    """Check ``members`` against the path, link, duplicate and size rules.

    Every record is validated before any rule is applied.  ``budget`` defaults
    to ``Budget()``.  An empty list is valid.
    """
    if not isinstance(members, (list, tuple)):
        raise TarManifestError("members must be a list or tuple")
    if budget is None:
        budget = Budget()
    elif not isinstance(budget, Budget):
        raise TarManifestError("budget must be a Budget")
    records = [_to_record(item, index) for index, item in enumerate(members)]

    violations: list[Violation] = []
    seen: set[tuple[bool, tuple[str, ...]]] = set()
    total = 0
    for index, record in enumerate(records):
        path = record.path.replace("\\", "/")
        parts = _segments(path)
        rooted = path.startswith("/")
        key = (rooted, tuple(parts))
        broken = (
            ("absolute_path", rooted or _DRIVE.match(path) is not None),
            ("path_traversal", ".." in parts),
            ("symlink", record.kind == "symlink"),
            ("hardlink", record.kind == "hardlink"),
            ("duplicate_path", key in seen),
            ("member_too_large", record.size > budget.max_member_size),
        )
        violations.extend(
            Violation(code, index, record.path) for code, failed in broken if failed
        )
        seen.add(key)
        total += record.size

    if total > budget.max_total_size:
        violations.append(Violation("total_too_large"))
    if len(records) > budget.max_members:
        violations.append(Violation("too_many_members"))
    return ManifestReport(len(records), total, tuple(violations))
