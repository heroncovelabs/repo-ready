"""Validate archive member lists before anything is extracted (variant d28d-064).

A :class:`ManifestEntry` describes one archive member: its path, size in
bytes, kind (``"file"``, ``"dir"``, ``"symlink"`` or ``"hardlink"``) and, for
links, the link target.  :func:`validate_manifest` checks a sequence of
entries against a :class:`ManifestPolicy` and returns a
:class:`ManifestReport` listing every problem found:

* ``absolute`` - the path is rooted (``/x``, ``\\x`` or ``C:x``);
* ``traversal`` - the path contains a ``..`` segment;
* ``invalid_path`` - the path holds a backslash or control character, or
  names the archive root itself (``.``, ``./``);
* ``symlink`` - a link member while the policy forbids links;
* ``link_escape`` - an allowed link whose target resolves outside the root;
* ``duplicate`` - the normalized path was already seen earlier in the list;
* ``member_too_large`` - one member exceeds ``max_member_bytes``;
* ``total_too_large`` / ``too_many_members`` - archive-wide budgets.

Malformed input (wrong types, negative sizes, unknown kinds, missing link
targets) is a programming error and raises :class:`ManifestError` instead of
being reported.  Issues are emitted in input order, per-member checks in the
order listed above, archive-wide issues last, so reports are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KINDS = ("file", "dir", "symlink", "hardlink")
LINK_KINDS = frozenset({"symlink", "hardlink"})
_RECORD_KEYS = frozenset({"path", "size", "kind", "link_target"})


class ManifestError(ValueError):
    """Raised for malformed entries, records or policies."""


class ManifestViolationError(ManifestError):
    """Raised by :func:`assert_safe_manifest` when a manifest has issues."""

    def __init__(self, report: ManifestReport) -> None:
        self.report = report
        lines = [f"{len(report.issues)} manifest issue(s):"]
        lines.extend(f"  {issue.describe()}" for issue in report.issues)
        super().__init__("\n".join(lines))


def _check_size(name: str, value: object, *, optional: bool) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        expected = "None or a non-negative integer" if optional else "a non-negative integer"
        raise ManifestError(f"{name} must be {expected}, got {value!r}")


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member as listed in the manifest."""

    path: str
    size: int = 0
    kind: str = "file"
    link_target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ManifestError(f"path must be a non-empty string, got {self.path!r}")
        _check_size("size", self.size, optional=False)
        if self.kind not in KINDS:
            raise ManifestError(f"{self.path!r}: kind must be one of {', '.join(KINDS)}, got {self.kind!r}")
        if self.kind in LINK_KINDS:
            if not isinstance(self.link_target, str) or not self.link_target:
                raise ManifestError(f"{self.path!r}: {self.kind} needs a non-empty link_target")
        elif self.link_target is not None:
            raise ManifestError(f"{self.path!r}: link_target is only valid for links")


@dataclass(frozen=True)
class ManifestPolicy:
    """Budgets and switches applied by :func:`validate_manifest`.

    ``None`` disables a budget.  ``case_insensitive`` makes ``A.txt`` and
    ``a.txt`` collide, as they would on a case-insensitive filesystem.
    """

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    max_members: int | None = None
    allow_links: bool = False
    case_insensitive: bool = False

    def __post_init__(self) -> None:
        _check_size("max_member_bytes", self.max_member_bytes, optional=True)
        _check_size("max_total_bytes", self.max_total_bytes, optional=True)
        _check_size("max_members", self.max_members, optional=True)
        for name in ("allow_links", "case_insensitive"):
            if not isinstance(getattr(self, name), bool):
                raise ManifestError(f"{name} must be a bool, got {getattr(self, name)!r}")


@dataclass(frozen=True)
class ManifestIssue:
    """A problem found in the manifest.

    ``index`` is the member's position in the input, or ``None`` for
    archive-wide issues.
    """

    index: int | None
    path: str
    code: str
    message: str

    def describe(self) -> str:
        where = "archive" if self.index is None else f"#{self.index} {self.path!r}"
        return f"{where}: {self.code}: {self.message}"


@dataclass(frozen=True)
class ManifestReport:
    """Result of :func:`validate_manifest`."""

    issues: tuple[ManifestIssue, ...]
    member_count: int
    total_bytes: int

    @property
    def ok(self) -> bool:
        return not self.issues

    def codes(self) -> tuple[str, ...]:
        return tuple(issue.code for issue in self.issues)


def normalize_member_path(path: str) -> str:
    """Return ``path`` with empty and ``.`` segments and trailing slashes removed.

    ``..`` segments are kept so callers can still detect traversal.
    """
    if not isinstance(path, str):
        raise ManifestError(f"path must be a string, got {path!r}")
    return "/".join(part for part in path.split("/") if part not in ("", "."))


def _is_absolute(path: str) -> bool:
    return path.startswith(("/", "\\")) or (len(path) >= 2 and path[1] == ":" and path[0].isalpha())


def _path_issue(path: str) -> tuple[str, str] | None:
    if _is_absolute(path):
        return "absolute", "member path is absolute"
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return "invalid_path", "member path contains a control character"
    if "\\" in path:
        return "invalid_path", "member path contains a backslash"
    normalized = normalize_member_path(path)
    if ".." in normalized.split("/"):
        return "traversal", "member path contains a '..' segment"
    if not normalized:
        return "invalid_path", "member path names the archive root"
    return None


def _link_escapes(entry: ManifestEntry) -> bool:
    target = entry.link_target or ""
    if _is_absolute(target) or "\\" in target:
        return True
    # Symlinks resolve relative to their own directory, hardlinks to the root.
    parts = normalize_member_path(entry.path).split("/")[:-1] if entry.kind == "symlink" else []
    for part in normalize_member_path(target).split("/"):
        if part == "..":
            if not parts:
                return True
            parts.pop()
        elif part:
            parts.append(part)
    return False


def validate_manifest(
    entries: Iterable[ManifestEntry], policy: ManifestPolicy | None = None
) -> ManifestReport:
    """Check ``entries`` against ``policy`` (default: no budgets, no links)."""
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise ManifestError(f"policy must be a ManifestPolicy, got {type(policy).__name__}")
    if isinstance(entries, (str, bytes)):
        raise ManifestError("entries must be an iterable of ManifestEntry, not a string")
    try:
        members = tuple(entries)
    except TypeError:
        raise ManifestError("entries must be an iterable of ManifestEntry") from None
    for index, entry in enumerate(members):
        if not isinstance(entry, ManifestEntry):
            raise ManifestError(f"entry #{index} must be a ManifestEntry, got {type(entry).__name__}")

    issues: list[ManifestIssue] = []
    seen: dict[str, int] = {}
    total = 0
    for index, entry in enumerate(members):

        def add(code: str, message: str) -> None:
            issues.append(ManifestIssue(index, entry.path, code, message))

        path_issue = _path_issue(entry.path)
        if path_issue is not None:
            add(*path_issue)
        if entry.kind in LINK_KINDS:
            if not policy.allow_links:
                add("symlink", f"{entry.kind} members are not allowed")
            elif _link_escapes(entry):
                add("link_escape", f"link target {entry.link_target!r} resolves outside the archive")
        key = normalize_member_path(entry.path)
        if policy.case_insensitive:
            key = key.casefold()
        if key in seen:
            add("duplicate", f"duplicates member #{seen[key]}")
        else:
            seen[key] = index
        if policy.max_member_bytes is not None and entry.size > policy.max_member_bytes:
            add("member_too_large", f"{entry.size} bytes exceeds limit of {policy.max_member_bytes}")
        total += entry.size

    if policy.max_total_bytes is not None and total > policy.max_total_bytes:
        issues.append(
            ManifestIssue(None, "", "total_too_large", f"{total} bytes exceeds limit of {policy.max_total_bytes}")
        )
    if policy.max_members is not None and len(members) > policy.max_members:
        issues.append(
            ManifestIssue(None, "", "too_many_members", f"{len(members)} members exceeds limit of {policy.max_members}")
        )
    return ManifestReport(issues=tuple(issues), member_count=len(members), total_bytes=total)


def assert_safe_manifest(
    entries: Iterable[ManifestEntry], policy: ManifestPolicy | None = None
) -> ManifestReport:
    """Like :func:`validate_manifest` but raise :class:`ManifestViolationError` on issues."""
    report = validate_manifest(entries, policy)
    if not report.ok:
        raise ManifestViolationError(report)
    return report


def entries_from_records(records: Iterable[Mapping[str, object]]) -> tuple[ManifestEntry, ...]:
    """Build entries from mappings with keys ``path``, ``size``, ``kind``, ``link_target``.

    Only ``path`` is required; unknown keys raise :class:`ManifestError`.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of mappings")
    try:
        items = tuple(records)
    except TypeError:
        raise ManifestError("records must be an iterable of mappings") from None
    entries = []
    for index, record in enumerate(items):
        if not isinstance(record, Mapping):
            raise ManifestError(f"record #{index} must be a mapping, got {type(record).__name__}")
        unknown = sorted(str(key) for key in record.keys() - _RECORD_KEYS)
        if unknown:
            raise ManifestError(f"record #{index} has unknown keys: {', '.join(unknown)}")
        if "path" not in record:
            raise ManifestError(f"record #{index} is missing 'path'")
        try:
            entries.append(ManifestEntry(**record))
        except ManifestError as exc:
            raise ManifestError(f"record #{index}: {exc}") from None
    return tuple(entries)
