"""Validate archive member lists before anything is extracted (variant d28d-004).

An archive is described as a sequence of :class:`ArchiveMember` records (or
plain mappings parsed by :func:`parse_member`).  :func:`validate_manifest`
checks them against a :class:`ManifestPolicy` and returns a
:class:`ManifestReport` listing every :class:`ManifestIssue`:

* ``absolute`` - the name is rooted (``/etc/passwd``, ``C:\\x``);
* ``traversal`` - the name climbs above the archive root (``../x``);
* ``link`` - a symlink or hard link while the policy forbids links;
* ``link_escape`` - an allowed link whose target is absolute or leaves the root;
* ``duplicate`` - a name that normalizes to an earlier member's path;
* ``member_too_large`` / ``total_too_large`` / ``too_many_members`` - budgets.

Backslashes are treated as separators and ``.``/empty segments are dropped, so
``./a//b`` and ``a\\b`` both normalize to ``a/b``.  Budgets are inclusive: a
member exactly at ``max_member_size`` passes.  Malformed records (wrong types,
empty names, NUL bytes, negative sizes, unknown kinds) raise
:class:`TarManifestError` instead of being reported as issues.  Issues are
ordered by member index and then code, so reports are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

FILE = "file"
DIRECTORY = "dir"
SYMLINK = "symlink"
HARDLINK = "hardlink"
KINDS = frozenset({FILE, DIRECTORY, SYMLINK, HARDLINK})
LINK_KINDS = frozenset({SYMLINK, HARDLINK})

ABSOLUTE = "absolute"
TRAVERSAL = "traversal"
LINK = "link"
LINK_ESCAPE = "link_escape"
DUPLICATE = "duplicate"
MEMBER_TOO_LARGE = "member_too_large"
TOTAL_TOO_LARGE = "total_too_large"
TOO_MANY_MEMBERS = "too_many_members"

_DRIVE = re.compile(r"^[A-Za-z]:")
_RECORD_KEYS = frozenset({"name", "size", "kind", "link_target"})


class TarManifestError(ValueError):
    """Raised for malformed members, records, or policies."""


class UnsafeManifestError(TarManifestError):
    """Raised by :func:`assert_safe_manifest` when a manifest has issues."""

    def __init__(self, issues: tuple[ManifestIssue, ...]) -> None:
        self.issues = issues
        lines = [f"{len(issues)} unsafe archive member issue(s):"]
        lines.extend(f"  {issue.describe()}" for issue in issues)
        super().__init__("\n".join(lines))


def _check_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TarManifestError(f"{label} must be a non-empty string")
    if "\x00" in value:
        raise TarManifestError(f"{label} must not contain NUL bytes: {value!r}")
    return value


def _check_limit(value: object, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TarManifestError(f"{label} must be a non-negative integer or None")


@dataclass(frozen=True)
class ArchiveMember:
    """One archive entry: its raw ``name``, ``size`` in bytes, and ``kind``.

    Only files may have a non-zero size; ``link_target`` is required for
    symlinks and hard links and forbidden otherwise.
    """

    name: str
    size: int = 0
    kind: str = FILE
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "member name")
        if self.kind not in KINDS:
            raise TarManifestError(
                f"member {self.name!r}: kind must be one of {sorted(KINDS)}, got {self.kind!r}"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise TarManifestError(f"member {self.name!r}: size must be a non-negative integer")
        if self.kind != FILE and self.size != 0:
            raise TarManifestError(f"member {self.name!r}: only files may have a size")
        if self.kind in LINK_KINDS:
            _check_name(self.link_target, f"member {self.name!r}: link_target")
        elif self.link_target is not None:
            raise TarManifestError(f"member {self.name!r}: only links may have a link_target")


@dataclass(frozen=True)
class ManifestPolicy:
    """Budgets and link rules; ``None`` disables a budget."""

    max_member_size: int | None = None
    max_total_size: int | None = None
    max_members: int | None = None
    allow_links: bool = False

    def __post_init__(self) -> None:
        _check_limit(self.max_member_size, "max_member_size")
        _check_limit(self.max_total_size, "max_total_size")
        _check_limit(self.max_members, "max_members")
        if not isinstance(self.allow_links, bool):
            raise TarManifestError("allow_links must be a bool")


@dataclass(frozen=True, order=True)
class ManifestIssue:
    """A policy violation by the member at ``index`` (its raw ``name``)."""

    index: int
    code: str
    name: str
    detail: str = field(default="", compare=False)

    def describe(self) -> str:
        suffix = f": {self.detail}" if self.detail else ""
        return f"#{self.index} {self.name!r} [{self.code}]{suffix}"


@dataclass(frozen=True)
class ManifestReport:
    """Validation result: issues in order, safe paths sorted, total file bytes."""

    issues: tuple[ManifestIssue, ...]
    paths: tuple[str, ...]
    total_size: int

    @property
    def ok(self) -> bool:
        return not self.issues


def _resolve(name: str, base: tuple[str, ...] = ()) -> tuple[str, str | None]:
    """Normalize ``name`` relative to ``base``; return ``(path, issue_code)``."""
    text = name.replace("\\", "/")
    if text.startswith("/") or _DRIVE.match(text):
        return text, ABSOLUTE
    parts = list(base)
    for segment in text.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not parts:
                return text, TRAVERSAL
            parts.pop()
        else:
            parts.append(segment)
    return "/".join(parts) or ".", None


def parse_member(record: Mapping[str, object]) -> ArchiveMember:
    """Build an :class:`ArchiveMember` from a mapping with known keys only."""
    if not isinstance(record, Mapping):
        raise TarManifestError(f"member record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise TarManifestError(f"member record has unknown keys: {unknown}")
    if "name" not in record:
        raise TarManifestError("member record is missing 'name'")
    return ArchiveMember(**record)  # type: ignore[arg-type]


def _coerce(member: object) -> ArchiveMember:
    if isinstance(member, ArchiveMember):
        return member
    if isinstance(member, Mapping):
        return parse_member(member)
    raise TarManifestError(
        f"members must be ArchiveMember or mapping records, got {type(member).__name__}"
    )


def validate_manifest(
    members: Iterable[ArchiveMember | Mapping[str, object]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check every member against ``policy`` (default: no budgets, no links)."""
    if isinstance(members, (str, bytes, Mapping)) or not isinstance(members, Iterable):
        raise TarManifestError("members must be an iterable of member records")
    policy = ManifestPolicy() if policy is None else policy
    if not isinstance(policy, ManifestPolicy):
        raise TarManifestError("policy must be a ManifestPolicy")

    issues: list[ManifestIssue] = []
    seen: set[str] = set()
    total = 0
    total_reported = False
    for index, raw in enumerate(members):
        member = _coerce(raw)

        def report(code: str, detail: str = "") -> None:
            issues.append(ManifestIssue(index, code, member.name, detail))

        if policy.max_members is not None and index == policy.max_members:
            report(TOO_MANY_MEMBERS, f"limit is {policy.max_members}")

        path, path_issue = _resolve(member.name)
        if path_issue is not None:
            report(path_issue)
        elif path in seen:
            report(DUPLICATE, f"normalizes to {path!r}")
        else:
            seen.add(path)

        if member.kind in LINK_KINDS:
            if not policy.allow_links:
                report(LINK, f"{member.kind} to {member.link_target!r}")
            elif path_issue is None:
                parent = tuple(path.split("/")[:-1]) if path != "." else ()
                base = parent if member.kind == SYMLINK else ()
                _, target_issue = _resolve(member.link_target or "", base)
                if target_issue is not None:
                    report(LINK_ESCAPE, f"{target_issue} target {member.link_target!r}")

        if policy.max_member_size is not None and member.size > policy.max_member_size:
            report(MEMBER_TOO_LARGE, f"{member.size} > {policy.max_member_size}")
        total += member.size
        if (
            policy.max_total_size is not None
            and not total_reported
            and total > policy.max_total_size
        ):
            total_reported = True
            report(TOTAL_TOO_LARGE, f"running total {total} > {policy.max_total_size}")

    return ManifestReport(
        issues=tuple(sorted(issues)),
        paths=tuple(sorted(seen)),
        total_size=total,
    )


def assert_safe_manifest(
    members: Iterable[ArchiveMember | Mapping[str, object]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Return the report, raising :class:`UnsafeManifestError` if it has issues."""
    report = validate_manifest(members, policy)
    if report.issues:
        raise UnsafeManifestError(report.issues)
    return report
