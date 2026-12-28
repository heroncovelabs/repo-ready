"""Validate archive member path lists before extraction (variant d28d-134).

A manifest is a sequence of member records, each naming a path inside the
archive, its size in bytes, its kind (``file``, ``dir`` or ``symlink``) and,
for symlinks, the link target.  Records may be :class:`ManifestEntry`
instances or mappings with the same keys.

:func:`validate_manifest` checks every member for:

* absolute paths (``/etc/passwd``, ``C:/x``) and ``..`` traversal;
* symlinks, which are rejected unless explicitly allowed, and whose targets
  must then stay inside the archive root;
* per-member and total size budgets;
* duplicate entries, compared after normalising ``.`` components, repeated
  and trailing separators, and backslashes.

Policy violations are reported as :class:`ManifestIssue` values in input
order; records that are malformed (wrong types, empty paths, negative sizes,
unknown kinds) raise :class:`ManifestError` instead, because no meaningful
report can be produced for them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, get_args

EntryKind = Literal["file", "dir", "symlink"]
IssueCode = Literal[
    "absolute_path",
    "path_traversal",
    "symlink",
    "link_escape",
    "member_too_large",
    "total_budget_exceeded",
    "duplicate",
]

_KINDS: frozenset[str] = frozenset(get_args(EntryKind))
_RECORD_KEYS = frozenset({"path", "size", "kind", "link_target"})
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class ManifestError(ValueError):
    """Raised for malformed manifest records or invalid validation options."""


@dataclass(frozen=True)
class ManifestEntry:
    """One archive member as listed in a manifest."""

    path: str
    size: int = 0
    kind: EntryKind = "file"
    link_target: str | None = None


@dataclass(frozen=True)
class ManifestIssue:
    """A policy violation found for the member at ``index``."""

    index: int
    path: str
    code: IssueCode
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of :func:`validate_manifest`."""

    entries: tuple[ManifestEntry, ...]
    issues: tuple[ManifestIssue, ...]
    total_size: int

    @property
    def ok(self) -> bool:
        return not self.issues


def normalize_member_path(path: str) -> str:
    """Return ``path`` with backslashes, ``.`` and empty components removed.

    ``..`` components are kept so traversal stays detectable, and a leading
    separator is preserved so absolute paths stay absolute.
    """
    unified = path.replace("\\", "/")
    parts = [part for part in unified.split("/") if part not in ("", ".")]
    prefix = "/" if unified.startswith("/") else ""
    return prefix + "/".join(parts)


def validate_manifest(
    records: Iterable[ManifestEntry | Mapping[str, object]],
    *,
    max_member_size: int | None = None,
    max_total_size: int | None = None,
    allow_symlinks: bool = False,
) -> ManifestReport:
    """Validate ``records`` and report every policy violation in input order.

    Budgets are inclusive: a member of exactly ``max_member_size`` bytes, or a
    manifest totalling exactly ``max_total_size`` bytes, is accepted.  The
    total budget issue is reported once, on the member that first exceeds it.
    """
    _check_budget("max_member_size", max_member_size)
    _check_budget("max_total_size", max_total_size)
    if not isinstance(allow_symlinks, bool):
        raise ManifestError("allow_symlinks must be a bool")
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of manifest entries")

    entries = tuple(_coerce_entry(index, record) for index, record in enumerate(records))
    issues: list[ManifestIssue] = []
    seen: dict[str, int] = {}
    total = 0
    budget_reported = False

    for index, entry in enumerate(entries):
        def report(code: IssueCode, message: str) -> None:
            issues.append(ManifestIssue(index, entry.path, code, message))

        normalized = normalize_member_path(entry.path)
        if _is_absolute(normalized):
            report("absolute_path", "member path is absolute")
        elif ".." in normalized.split("/"):
            report("path_traversal", "member path contains '..' components")

        if entry.kind == "symlink":
            if not allow_symlinks:
                report("symlink", "symlink members are not allowed")
            elif not _link_stays_inside(normalized, entry.link_target or ""):
                report("link_escape", "symlink target points outside the archive")

        if max_member_size is not None and entry.size > max_member_size:
            report(
                "member_too_large",
                f"member size {entry.size} exceeds limit {max_member_size}",
            )
        total += entry.size
        if max_total_size is not None and total > max_total_size and not budget_reported:
            budget_reported = True
            report(
                "total_budget_exceeded",
                f"total size {total} exceeds budget {max_total_size}",
            )

        first = seen.setdefault(normalized, index)
        if first != index:
            report("duplicate", f"duplicates member at index {first}")

    return ManifestReport(entries=entries, issues=tuple(issues), total_size=total)


def _check_budget(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an int or None")
    if value < 0:
        raise ManifestError(f"{name} must be non-negative")


def _coerce_entry(index: int, record: object) -> ManifestEntry:
    if isinstance(record, ManifestEntry):
        entry = record
    elif isinstance(record, Mapping):
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise ManifestError(f"record {index}: unknown keys {unknown}")
        if "path" not in record:
            raise ManifestError(f"record {index}: missing 'path'")
        entry = ManifestEntry(
            path=record["path"],  # type: ignore[arg-type]
            size=record.get("size", 0),  # type: ignore[arg-type]
            kind=record.get("kind", "file"),  # type: ignore[arg-type]
            link_target=record.get("link_target"),  # type: ignore[arg-type]
        )
    else:
        raise ManifestError(f"record {index}: expected ManifestEntry or mapping")

    if not isinstance(entry.path, str) or not entry.path:
        raise ManifestError(f"record {index}: path must be a non-empty string")
    if "\x00" in entry.path:
        raise ManifestError(f"record {index}: path contains a NUL byte")
    if not normalize_member_path(entry.path):
        raise ManifestError(f"record {index}: path names the archive root")
    if isinstance(entry.size, bool) or not isinstance(entry.size, int):
        raise ManifestError(f"record {index}: size must be an int")
    if entry.size < 0:
        raise ManifestError(f"record {index}: size must be non-negative")
    if entry.kind not in _KINDS:
        raise ManifestError(f"record {index}: unknown kind {entry.kind!r}")
    if entry.kind != "file" and entry.size != 0:
        raise ManifestError(f"record {index}: {entry.kind} members must have size 0")
    if entry.kind == "symlink":
        target = entry.link_target
        if not isinstance(target, str) or not target or "\x00" in target:
            raise ManifestError(f"record {index}: symlink needs a non-empty link_target")
    elif entry.link_target is not None:
        raise ManifestError(f"record {index}: link_target is only valid for symlinks")
    return entry


def _is_absolute(normalized: str) -> bool:
    return normalized.startswith("/") or bool(_DRIVE_RE.match(normalized))


def _link_stays_inside(normalized_path: str, target: str) -> bool:
    normalized_target = normalize_member_path(target)
    if _is_absolute(normalized_target):
        return False
    depth = normalized_path.count("/")
    for part in normalized_target.split("/") if normalized_target else []:
        depth += -1 if part == ".." else 1
        if depth < 0:
            return False
    return True
