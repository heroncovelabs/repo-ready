"""Validate archive member path lists before extraction (variant d28d-114).

A manifest is a sequence of :class:`MemberRecord` values (or plain mappings
with the same keys) describing the members of a tar-like archive.
:func:`validate_manifest` checks them against a :class:`ManifestPolicy` and
returns a :class:`ManifestReport` listing every :class:`Violation`:

* ``absolute`` - the member path is absolute (``/etc/x`` or ``C:/x``);
* ``traversal`` - the member path climbs above the archive root via ``..``;
* ``empty_path`` - a non-directory member normalizes to the archive root;
* ``symlink`` - a symbolic link while the policy disallows them;
* ``link_escape`` - a link target that is absolute or resolves outside the
  archive root;
* ``duplicate`` - a member whose normalized path was already seen;
* ``member_size`` - a file larger than ``max_member_bytes``;
* ``total_size`` - the file that pushes the running total past
  ``max_total_bytes`` (reported once).

Backslashes are treated as path separators, since that is how they behave
when an archive is extracted on Windows.  Malformed records and policies
(wrong types, negative sizes, unknown kinds, NUL bytes) raise
:class:`ManifestError` instead of being reported.  Violations are ordered by
member index and then by code, so reports are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

FILE = "file"
DIRECTORY = "dir"
SYMLINK = "symlink"
HARDLINK = "hardlink"
KINDS = frozenset({FILE, DIRECTORY, SYMLINK, HARDLINK})
_LINK_KINDS = frozenset({SYMLINK, HARDLINK})
_RECORD_KEYS = frozenset({"path", "size", "kind", "link_target"})
_DRIVE = re.compile(r"^[A-Za-z]:")


class ManifestError(ValueError):
    """Raised for malformed member records or policies."""


def _check_size(name: str, value: object, *, optional: bool) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ManifestError(f"{name} must be >= 0, got {value}")


def _check_path_text(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise ManifestError(f"{name} must be a string, got {type(value).__name__}")
    if not value:
        raise ManifestError(f"{name} must be non-empty")
    if "\x00" in value:
        raise ManifestError(f"{name} must not contain NUL bytes")


@dataclass(frozen=True)
class MemberRecord:
    """One archive member: its path, size in bytes, kind and link target."""

    path: str
    size: int = 0
    kind: str = FILE
    link_target: str | None = None

    def __post_init__(self) -> None:
        _check_path_text("path", self.path)
        _check_size("size", self.size, optional=False)
        if self.kind not in KINDS:
            raise ManifestError(
                f"kind must be one of {sorted(KINDS)}, got {self.kind!r}"
            )
        if self.kind in _LINK_KINDS:
            _check_path_text("link_target", self.link_target)
        elif self.link_target is not None:
            raise ManifestError(f"link_target is only valid for links, not {self.kind}")
        if self.kind != FILE and self.size != 0:
            raise ManifestError(f"{self.kind} members must have size 0")


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by :func:`validate_manifest`; ``None`` means unlimited."""

    max_member_bytes: int | None = None
    max_total_bytes: int | None = None
    allow_symlinks: bool = False

    def __post_init__(self) -> None:
        _check_size("max_member_bytes", self.max_member_bytes, optional=True)
        _check_size("max_total_bytes", self.max_total_bytes, optional=True)
        if not isinstance(self.allow_symlinks, bool):
            raise ManifestError("allow_symlinks must be a bool")


@dataclass(frozen=True)
class Violation:
    """A policy violation found on the member at ``index``."""

    index: int
    path: str
    code: str
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """Result of :func:`validate_manifest`."""

    member_count: int
    total_bytes: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def split_member_path(path: str) -> tuple[bool, tuple[str, ...] | None]:
    """Return ``(is_absolute, segments)`` for an archive path.

    ``segments`` is the normalized path (``.`` and empty segments dropped,
    ``..`` resolved) or ``None`` if ``..`` climbs above the root.
    """
    _check_path_text("path", path)
    text = path.replace("\\", "/")
    is_absolute = text.startswith("/") or bool(_DRIVE.match(text))
    return is_absolute, _resolve((), text.split("/"))


def _resolve(base: tuple[str, ...], parts: Iterable[str]) -> tuple[str, ...] | None:
    stack = list(base)
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                return None
            stack.pop()
        else:
            stack.append(part)
    return tuple(stack)


def _coerce(record: object, index: int) -> MemberRecord:
    if isinstance(record, MemberRecord):
        return record
    if not isinstance(record, Mapping):
        raise ManifestError(
            f"record {index} must be a MemberRecord or mapping, "
            f"got {type(record).__name__}"
        )
    unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise ManifestError(f"record {index} has unknown keys: {unknown}")
    if "path" not in record:
        raise ManifestError(f"record {index} is missing 'path'")
    try:
        return MemberRecord(**record)
    except ManifestError as exc:
        raise ManifestError(f"record {index}: {exc}") from None


def _link_violation(member: MemberRecord, segments: tuple[str, ...]) -> str | None:
    assert member.link_target is not None
    target_absolute, _ = split_member_path(member.link_target)
    if target_absolute:
        return f"link target {member.link_target!r} is absolute"
    # Symlinks resolve relative to their own directory, hardlinks to the root.
    base = segments[:-1] if member.kind == SYMLINK else ()
    parts = member.link_target.replace("\\", "/").split("/")
    if _resolve(base, parts) is None:
        return f"link target {member.link_target!r} escapes the archive root"
    return None


def validate_manifest(
    records: Iterable[MemberRecord | Mapping[str, object]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check archive members against ``policy`` and report every violation."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise ManifestError("records must be an iterable of member records")
    if policy is None:
        policy = ManifestPolicy()
    elif not isinstance(policy, ManifestPolicy):
        raise ManifestError("policy must be a ManifestPolicy")

    members = [_coerce(record, index) for index, record in enumerate(records)]
    violations: list[Violation] = []
    seen: dict[str, int] = {}
    total = 0
    total_reported = False

    for index, member in enumerate(members):
        found: list[tuple[str, str]] = []
        is_absolute, segments = split_member_path(member.path)
        if is_absolute:
            found.append(("absolute", "path is absolute"))
        if segments is None:
            found.append(("traversal", "path escapes the archive root"))
        else:
            if not segments and member.kind != DIRECTORY:
                found.append(("empty_path", "path resolves to the archive root"))
            key = "/".join(segments)
            if key in seen:
                found.append(("duplicate", f"duplicates member {seen[key]}"))
            else:
                seen[key] = index
            if member.kind in _LINK_KINDS:
                escape = _link_violation(member, segments)
                if escape is not None:
                    found.append(("link_escape", escape))
        if member.kind == SYMLINK and not policy.allow_symlinks:
            found.append(("symlink", "symbolic links are not allowed"))

        limit = policy.max_member_bytes
        if limit is not None and member.size > limit:
            found.append(("member_size", f"size {member.size} exceeds {limit}"))
        total += member.size
        budget = policy.max_total_bytes
        if budget is not None and total > budget and not total_reported:
            total_reported = True
            found.append(("total_size", f"running total {total} exceeds {budget}"))

        violations.extend(
            Violation(index, member.path, code, message)
            for code, message in sorted(found)
        )

    return ManifestReport(
        member_count=len(members),
        total_bytes=total,
        violations=tuple(violations),
    )
