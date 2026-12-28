"""Validate archive member listings before extraction (variant d28d-084).

A manifest is a sequence of archive members, each described by a path, a size
in bytes, a kind (``file``, ``dir``, ``symlink`` or ``hardlink``) and, for
links, a target.  :func:`validate_manifest` checks the listing against the
usual extraction hazards:

* absolute paths (``/etc/passwd``, ``C:/x``) and ``..`` traversal;
* symbolic and hard links, which are rejected unless explicitly allowed, and
  whose targets must then stay inside the extraction root;
* per-member and total size budgets, and a member count budget;
* duplicate entries, compared after path normalisation.

Backslashes are treated as path separators so Windows-style traversal is
caught too.  Malformed records (wrong types, negative sizes, unknown kinds,
NUL bytes) raise :class:`ManifestError`; policy violations are reported as
:class:`ManifestIssue` values sorted by path, then code, then message, so the
output is deterministic for a given input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

MemberKind = Literal["file", "dir", "symlink", "hardlink"]
IssueCode = Literal[
    "absolute",
    "traversal",
    "empty",
    "link",
    "link_escape",
    "member_too_large",
    "total_too_large",
    "too_many_members",
    "duplicate",
]

MEMBER_KINDS: tuple[MemberKind, ...] = ("file", "dir", "symlink", "hardlink")
_LINK_KINDS = frozenset({"symlink", "hardlink"})
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_RECORD_KEYS = frozenset({"path", "size", "kind", "link_target"})


class ManifestError(ValueError):
    """Raised when a member record or the limits are malformed."""


@dataclass(frozen=True)
class ArchiveMember:
    """One entry of an archive listing."""

    path: str
    size: int = 0
    kind: MemberKind = "file"
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_path_text(self.path, "path")
        _check_non_negative_int(self.size, "size")
        if self.kind not in MEMBER_KINDS:
            raise ManifestError(f"kind must be one of {', '.join(MEMBER_KINDS)}; got {self.kind!r}")
        if self.kind in _LINK_KINDS:
            if self.link_target is None:
                raise ManifestError(f"{self.kind} member {self.path!r} requires a link_target")
            _check_path_text(self.link_target, "link_target")
        elif self.link_target is not None:
            raise ManifestError(f"{self.kind} member {self.path!r} must not have a link_target")


@dataclass(frozen=True)
class ManifestLimits:
    """Budgets and policy switches applied by :func:`validate_manifest`.

    A budget of ``None`` disables that check.  Sizes are in bytes and limits
    are inclusive: a member exactly ``max_member_size`` bytes long is allowed.
    """

    max_members: int | None = 10_000
    max_member_size: int | None = 100 * 1024 * 1024
    max_total_size: int | None = 1024 * 1024 * 1024
    allow_links: bool = False

    def __post_init__(self) -> None:
        for name in ("max_members", "max_member_size", "max_total_size"):
            value = getattr(self, name)
            if value is not None:
                _check_non_negative_int(value, name)
        if not isinstance(self.allow_links, bool):
            raise ManifestError(f"allow_links must be a bool; got {type(self.allow_links).__name__}")


@dataclass(frozen=True)
class ManifestIssue:
    """A policy violation found in a manifest.

    ``path`` is the member path as given, or ``""`` for manifest-wide issues.
    """

    path: str
    code: IssueCode
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of :func:`validate_manifest`."""

    member_count: int
    total_size: int
    issues: tuple[ManifestIssue, ...]

    @property
    def ok(self) -> bool:
        """True when no issues were found."""
        return not self.issues


def parse_member(record: Mapping[str, object]) -> ArchiveMember:
    """Build an :class:`ArchiveMember` from a mapping such as a JSON object.

    Only ``path`` is required; ``size`` defaults to ``0`` and ``kind`` to
    ``"file"``.  Unknown keys are rejected.
    """
    if not isinstance(record, Mapping):
        raise ManifestError(f"member record must be a mapping; got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise ManifestError(f"unknown member record keys: {', '.join(unknown)}")
    if "path" not in record:
        raise ManifestError("member record is missing 'path'")
    link_target = record.get("link_target")
    if link_target is not None and not isinstance(link_target, str):
        raise ManifestError(f"link_target must be a string; got {type(link_target).__name__}")
    return ArchiveMember(
        path=cast(str, record["path"]),
        size=cast(int, record.get("size", 0)),
        kind=cast(MemberKind, record.get("kind", "file")),
        link_target=link_target,
    )


def normalize_member_path(path: str) -> tuple[str, ...]:
    """Split ``path`` into components, dropping empty and ``.`` parts.

    Backslashes count as separators.  ``..`` components are kept so callers
    can detect traversal.
    """
    _check_path_text(path, "path")
    return tuple(part for part in path.replace("\\", "/").split("/") if part not in ("", "."))


def is_absolute_member_path(path: str) -> bool:
    """True for POSIX-absolute, UNC/backslash-rooted or drive-letter paths."""
    _check_path_text(path, "path")
    return path.startswith(("/", "\\")) or bool(_DRIVE_RE.match(path))


def validate_manifest(
    members: Iterable[ArchiveMember | Mapping[str, object]],
    limits: ManifestLimits | None = None,
) -> ManifestReport:
    """Check ``members`` against ``limits`` and return a sorted report.

    Mappings are parsed with :func:`parse_member`.  An empty manifest is valid.
    """
    if isinstance(members, (str, bytes)) or not isinstance(members, Iterable):
        raise ManifestError("members must be an iterable of member records")
    limits = ManifestLimits() if limits is None else limits
    if not isinstance(limits, ManifestLimits):
        raise ManifestError(f"limits must be ManifestLimits; got {type(limits).__name__}")

    parsed = [item if isinstance(item, ArchiveMember) else parse_member(item) for item in members]
    issues: list[ManifestIssue] = []
    seen: set[tuple[str, ...]] = set()
    total_size = 0

    for member in parsed:
        total_size += member.size
        issues.extend(_path_issues(member))
        issues.extend(_link_issues(member, limits.allow_links))
        if limits.max_member_size is not None and member.size > limits.max_member_size:
            issues.append(
                ManifestIssue(
                    member.path,
                    "member_too_large",
                    f"size {member.size} exceeds the {limits.max_member_size} byte member budget",
                )
            )
        key = normalize_member_path(member.path)
        if key and key in seen:
            issues.append(ManifestIssue(member.path, "duplicate", f"duplicate entry for {'/'.join(key)!r}"))
        seen.add(key)

    if limits.max_members is not None and len(parsed) > limits.max_members:
        issues.append(
            ManifestIssue("", "too_many_members", f"{len(parsed)} members exceed the budget of {limits.max_members}")
        )
    if limits.max_total_size is not None and total_size > limits.max_total_size:
        issues.append(
            ManifestIssue(
                "",
                "total_too_large",
                f"total size {total_size} exceeds the {limits.max_total_size} byte budget",
            )
        )

    issues.sort(key=lambda issue: (issue.path, issue.code, issue.message))
    return ManifestReport(member_count=len(parsed), total_size=total_size, issues=tuple(issues))


def _path_issues(member: ArchiveMember) -> list[ManifestIssue]:
    if is_absolute_member_path(member.path):
        return [ManifestIssue(member.path, "absolute", "absolute paths are not allowed")]
    parts = normalize_member_path(member.path)
    if not parts:
        return [ManifestIssue(member.path, "empty", "path has no name components")]
    if ".." in parts:
        return [ManifestIssue(member.path, "traversal", "path contains '..' components")]
    return []


def _link_issues(member: ArchiveMember, allow_links: bool) -> list[ManifestIssue]:
    if member.link_target is None:
        return []
    if not allow_links:
        return [ManifestIssue(member.path, "link", f"{member.kind} members are not allowed")]
    if _link_escapes(member):
        return [
            ManifestIssue(member.path, "link_escape", f"link target {member.link_target!r} escapes the archive root")
        ]
    return []


def _link_escapes(member: ArchiveMember) -> bool:
    target = cast(str, member.link_target)
    if is_absolute_member_path(target):
        return True
    # Symlink targets resolve relative to the link's directory; hard link
    # targets name another member relative to the archive root.
    base = list(normalize_member_path(member.path)[:-1]) if member.kind == "symlink" else []
    for part in normalize_member_path(target):
        if part != "..":
            base.append(part)
        elif base:
            base.pop()
        else:
            return True
    return False


def _check_path_text(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string; got {type(value).__name__}")
    if not value:
        raise ManifestError(f"{name} must not be empty")
    if "\x00" in value:
        raise ManifestError(f"{name} must not contain NUL bytes")


def _check_non_negative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an int; got {type(value).__name__}")
    if value < 0:
        raise ManifestError(f"{name} must not be negative; got {value}")
