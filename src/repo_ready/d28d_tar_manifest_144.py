"""Validate an archive member list before anything is extracted.

``validate_manifest`` takes the member records of a tar-like archive (as
``MemberRecord`` objects or plain mappings) and reports every problem that
would make extracting it unsafe:

- ``absolute``: the member name is rooted (``/x``, ``\\x``, ``C:x``);
- ``traversal``: the member name contains a ``..`` component;
- ``symlink``: a symbolic or hard link while links are not allowed;
- ``link_escape``: an allowed link whose target resolves outside the root;
- ``member_too_large``: a file larger than ``max_member_size``;
- ``total_too_large``: the first file whose running total exceeds
  ``max_total_size``;
- ``duplicate``: a later entry whose normalised name was already seen.

Malformed records or policies raise ``ManifestError``; policy violations are
returned in a ``ManifestReport`` whose violations are sorted by member name,
then code, so the same input always produces an identical report.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KINDS = ("file", "dir", "symlink", "hardlink")
LINK_KINDS = ("symlink", "hardlink")

_DRIVE = re.compile(r"^[A-Za-z]:")
_RECORD_KEYS = frozenset({"name", "size", "kind", "linkname"})


class ManifestError(ValueError):
    """Raised when a member record or policy is malformed."""


@dataclass(frozen=True)
class MemberRecord:
    """One archive member: its name, payload size, entry kind and link target."""

    name: str
    size: int = 0
    kind: str = "file"
    linkname: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ManifestError("member name must be a non-empty string")
        if "\x00" in self.name:
            raise ManifestError(f"member name contains NUL: {self.name!r}")
        if self.kind not in KINDS:
            raise ManifestError(f"unknown member kind {self.kind!r} for {self.name!r}")
        _require_size(self.size, f"size of {self.name!r}")
        if self.kind != "file" and self.size != 0:
            raise ManifestError(f"{self.kind} member {self.name!r} must have size 0")
        if self.kind in LINK_KINDS:
            if not isinstance(self.linkname, str) or not self.linkname:
                raise ManifestError(f"link member {self.name!r} needs a non-empty linkname")
            if "\x00" in self.linkname:
                raise ManifestError(f"linkname of {self.name!r} contains NUL")
        elif self.linkname is not None:
            raise ManifestError(f"{self.kind} member {self.name!r} must not have a linkname")


@dataclass(frozen=True)
class ManifestPolicy:
    """Limits applied by ``validate_manifest``; ``None`` sizes mean unlimited."""

    max_member_size: int | None = None
    max_total_size: int | None = None
    allow_links: bool = False

    def __post_init__(self) -> None:
        if self.max_member_size is not None:
            _require_size(self.max_member_size, "max_member_size")
        if self.max_total_size is not None:
            _require_size(self.max_total_size, "max_total_size")
        if not isinstance(self.allow_links, bool):
            raise ManifestError("allow_links must be a bool")


@dataclass(frozen=True)
class Violation:
    """One problem found with one member."""

    name: str
    code: str
    detail: str


@dataclass(frozen=True)
class ManifestReport:
    """Outcome of validating a member list.

    ``names`` are the normalised member names in input order, ``total_size``
    is the summed size of file members, and ``violations`` is sorted by
    ``(name, code, detail)``.
    """

    names: tuple[str, ...]
    total_size: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _require_size(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestError(f"{label} must be a non-negative integer, got {value!r}")


def parse_record(record: Mapping[str, object]) -> MemberRecord:
    """Build a ``MemberRecord`` from a mapping, rejecting unknown keys."""
    if not isinstance(record, Mapping):
        raise ManifestError(f"member record must be a mapping, got {type(record).__name__}")
    unknown = sorted(set(record) - _RECORD_KEYS, key=str)
    if unknown:
        raise ManifestError(f"unknown record keys: {unknown}")
    if "name" not in record:
        raise ManifestError("member record is missing 'name'")
    return MemberRecord(
        name=record["name"],  # type: ignore[arg-type]
        size=record.get("size", 0),  # type: ignore[arg-type]
        kind=record.get("kind", "file"),  # type: ignore[arg-type]
        linkname=record.get("linkname"),  # type: ignore[arg-type]
    )


def _parts(path: str) -> list[str]:
    return [part for part in re.split(r"[/\\]", path) if part not in ("", ".")]


def normalize_name(name: str) -> str:
    """Collapse separators and ``.`` components: ``./a//b/`` becomes ``a/b``."""
    return "/".join(_parts(name))


def _is_absolute(path: str) -> bool:
    return path.startswith(("/", "\\")) or bool(_DRIVE.match(path))


def _escapes_root(parts: list[str]) -> bool:
    depth = 0
    for part in parts:
        depth += -1 if part == ".." else 1
        if depth < 0:
            return True
    return False


def _link_violation(member: MemberRecord, name: str) -> Violation | None:
    target = member.linkname or ""
    if _is_absolute(target):
        return Violation(name, "link_escape", f"absolute target {target!r}")
    # Symlinks resolve against the member's directory; hard links against the root.
    base = _parts(name)[:-1] if member.kind == "symlink" else []
    if _escapes_root(base + _parts(target)):
        return Violation(name, "link_escape", f"target {target!r} leaves the archive root")
    return None


def validate_manifest(
    records: Iterable[MemberRecord | Mapping[str, object]],
    policy: ManifestPolicy | None = None,
) -> ManifestReport:
    """Check every member against ``policy`` and return a sorted report."""
    if isinstance(records, (str, bytes, Mapping)):
        raise ManifestError("records must be an iterable of member records")
    policy = ManifestPolicy() if policy is None else policy
    if not isinstance(policy, ManifestPolicy):
        raise ManifestError("policy must be a ManifestPolicy")

    members = [r if isinstance(r, MemberRecord) else parse_record(r) for r in records]
    names: list[str] = []
    violations: list[Violation] = []
    seen: set[str] = set()
    total = 0
    total_reported = False

    for member in members:
        name = normalize_name(member.name)
        if not name:
            raise ManifestError(f"member name {member.name!r} has no path components")
        names.append(name)

        if _is_absolute(member.name):
            violations.append(Violation(name, "absolute", f"rooted path {member.name!r}"))
        if ".." in _parts(member.name):
            violations.append(Violation(name, "traversal", f"'..' in {member.name!r}"))

        if member.kind in LINK_KINDS:
            if not policy.allow_links:
                violations.append(Violation(name, "symlink", f"{member.kind} to {member.linkname!r}"))
            else:
                escape = _link_violation(member, name)
                if escape is not None:
                    violations.append(escape)

        if member.kind == "file":
            limit = policy.max_member_size
            if limit is not None and member.size > limit:
                violations.append(
                    Violation(name, "member_too_large", f"{member.size} bytes exceeds {limit}")
                )
            total += member.size
            budget = policy.max_total_size
            if budget is not None and total > budget and not total_reported:
                total_reported = True
                violations.append(
                    Violation(name, "total_too_large", f"running total {total} exceeds {budget}")
                )

        if name in seen:
            violations.append(Violation(name, "duplicate", f"{name!r} already listed"))
        seen.add(name)

    violations.sort(key=lambda v: (v.name, v.code, v.detail))
    return ManifestReport(names=tuple(names), total_size=total, violations=tuple(violations))
