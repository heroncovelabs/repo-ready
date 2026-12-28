"""Validate a list of archive members before extraction (variant d28d-104).

:func:`validate_manifest` checks member records against path traversal, links,
size budgets and duplicate entries.  It only looks at the records it is given:
no archive is opened and the filesystem is never touched.

A record is a :class:`TarMember`, a mapping with the keys ``path``, ``size`` and
``type`` (``type`` defaults to ``"file"``; ``size`` is required for files), or a
bare path string.  A bare string is a regular file of zero bytes, so pass sizes
when the byte budgets matter.

Malformed records and budgets raise :class:`TarManifestError`.  Well-formed
records that break a rule are reported as :class:`Violation` entries.

Paths are compared after normalization: backslashes become ``/`` and ``.`` and
empty components are dropped.  Comparison is case-sensitive.  The result does
not depend on the order of the records.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PureWindowsPath

MEMBER_TYPES = ("file", "dir", "symlink", "hardlink")
_RECORD_KEYS = frozenset({"path", "size", "type"})


class TarManifestError(ValueError):
    """Raised for malformed input, and by :func:`assert_valid_manifest`."""


def _check_count(name: str, value: object) -> None:
    if type(value) is not int or value < 0:
        raise TarManifestError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class TarMember:
    """One archive member.  Only files may have a non-zero ``size``."""

    path: str
    size: int = 0
    type: str = "file"

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise TarManifestError(f"path must be a non-empty string, got {self.path!r}")
        if "\0" in self.path:
            raise TarManifestError(f"path must not contain NUL: {self.path!r}")
        _check_count("size", self.size)
        if not isinstance(self.type, str) or self.type not in MEMBER_TYPES:
            raise TarManifestError(f"unknown member type: {self.type!r}")
        if self.type != "file" and self.size:
            raise TarManifestError(f"{self.type} member must have size 0: {self.path!r}")


@dataclass(frozen=True)
class TarBudget:
    """Inclusive upper limits for a manifest."""

    max_members: int = 10_000
    max_file_bytes: int = 100 * 1024 * 1024
    max_total_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in ("max_members", "max_file_bytes", "max_total_bytes"):
            _check_count(name, getattr(self, name))


@dataclass(frozen=True, order=True)
class Violation:
    """A broken rule.  ``path`` is ``""`` for manifest-wide budgets.

    ``code`` is one of ``traversal``, ``symlink``, ``hardlink``, ``duplicate``,
    ``file_size``, ``member_count`` or ``total_size``.
    """

    path: str
    code: str
    message: str


@dataclass(frozen=True)
class ManifestReport:
    """The outcome of :func:`validate_manifest`.

    ``members`` holds the records that broke no per-member rule, with normalized
    paths, sorted by path.  Do not extract anything unless :attr:`ok` is true:
    manifest-wide budgets are not reflected in ``members``.  ``member_count``
    and ``total_bytes`` cover every record, including rejected ones.
    """

    members: tuple[TarMember, ...]
    violations: tuple[Violation, ...]
    member_count: int
    total_bytes: int

    @property
    def ok(self) -> bool:
        return not self.violations


def parse_member(record: object) -> TarMember:
    """Return ``record`` as a :class:`TarMember`, or raise :class:`TarManifestError`."""
    if isinstance(record, TarMember):
        return record
    if isinstance(record, str):
        return TarMember(record)
    if not isinstance(record, Mapping):
        raise TarManifestError(f"unsupported member record: {type(record).__name__}")
    unknown = sorted(repr(key) for key in record if key not in _RECORD_KEYS)
    if unknown:
        raise TarManifestError(f"unknown member keys: {', '.join(unknown)}")
    if "path" not in record:
        raise TarManifestError("member record is missing 'path'")
    member_type = record.get("type", "file")
    if member_type == "file" and "size" not in record:
        raise TarManifestError(f"file record is missing 'size': {record['path']!r}")
    return TarMember(record["path"], record.get("size", 0), member_type)


def _normalize(member: TarMember) -> str | None:
    """Return the normalized path of ``member``, or ``None`` if it is unsafe."""
    text = member.path.replace("\\", "/")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if text.startswith("/") or ".." in parts:
        return None
    if not parts:
        # "." and "./" name the extraction root, which only a directory may do.
        return "." if member.type == "dir" else None
    path = "/".join(parts)
    return None if PureWindowsPath(path).drive else path


def validate_manifest(
    records: Iterable[object], budget: TarBudget | None = None
) -> ManifestReport:
    """Check ``records`` against ``budget`` (default :class:`TarBudget`)."""
    if budget is None:
        budget = TarBudget()
    elif not isinstance(budget, TarBudget):
        raise TarManifestError(f"budget must be a TarBudget, got {type(budget).__name__}")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TarManifestError("records must be a sequence of member records")
    parsed = [parse_member(record) for record in records]
    normalized = [(member, _normalize(member)) for member in parsed]

    counts: dict[str, int] = {}
    for _, path in normalized:
        if path is not None:
            counts[path] = counts.get(path, 0) + 1

    violations = [
        Violation(path, "duplicate", f"path appears {count} times")
        for path, count in counts.items()
        if count > 1
    ]
    accepted = []
    for member, path in normalized:
        shown = member.path if path is None else path
        found = []
        if path is None:
            found.append(Violation(shown, "traversal", "path is unsafe to extract"))
        if member.type in ("symlink", "hardlink"):
            found.append(Violation(shown, member.type, f"{member.type} members are not allowed"))
        if member.size > budget.max_file_bytes:
            message = f"{member.size} bytes exceeds the limit of {budget.max_file_bytes}"
            found.append(Violation(shown, "file_size", message))
        violations.extend(found)
        if path is not None and not found and counts[path] == 1:
            accepted.append(TarMember(path, member.size, member.type))

    total = sum(member.size for member in parsed)
    if len(parsed) > budget.max_members:
        message = f"{len(parsed)} members exceeds the limit of {budget.max_members}"
        violations.append(Violation("", "member_count", message))
    if total > budget.max_total_bytes:
        message = f"{total} bytes exceeds the limit of {budget.max_total_bytes}"
        violations.append(Violation("", "total_size", message))

    return ManifestReport(
        members=tuple(sorted(accepted, key=lambda member: member.path)),
        violations=tuple(sorted(violations)),
        member_count=len(parsed),
        total_bytes=total,
    )


def assert_valid_manifest(
    records: Iterable[object], budget: TarBudget | None = None
) -> ManifestReport:
    """Return the report, or raise :class:`TarManifestError` listing violations."""
    report = validate_manifest(records, budget)
    if not report.ok:
        lines = [f"{len(report.violations)} manifest violation(s):"]
        lines.extend(
            f"  {item.code}: {item.path!r}: {item.message}" for item in report.violations
        )
        raise TarManifestError("\n".join(lines))
    return report
