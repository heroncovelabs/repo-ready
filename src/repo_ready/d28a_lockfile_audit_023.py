"""Stdlib-only audit of ``requirements.lock`` text (variant d28a-023).

Public API (all functions are pure: no I/O, no environment access):

- :func:`parse_lockfile` splits lock text into :class:`LockEntry` records and
  :class:`MalformedLine` records, in file order.
- :func:`find_unpinned` returns entries that are not pinned with a single
  exact ``==`` version (ranges, wildcards and missing specifiers all count).
- :func:`find_duplicates` returns normalized package names that appear more
  than once, with every version and line number involved.
- :func:`hash_coverage` returns the share of entries carrying at least one
  ``--hash=<algo>:<hex>`` option.
- :func:`audit_lockfile` runs all of the above and returns a
  :class:`LockfileAuditReport`.

Input that is not text raises :class:`LockfileAuditError`. Malformed lines do
not abort the audit; they are reported in ``malformed``. Messages never echo
raw lock lines, since those may carry credentials in index URLs.

Every returned collection is a tuple sorted by a stable key (package name,
then line number), so identical input always yields identical output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DuplicatePackage",
    "HashCoverage",
    "LockEntry",
    "LockfileAuditError",
    "LockfileAuditReport",
    "MalformedLine",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lockfile",
]

SUPPORTED_HASH_ALGORITHMS: dict[str, int] = {"sha256": 64, "sha384": 96, "sha512": 128}

_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_NAME_PREFIX_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXTRAS_RE = re.compile(r"^\[[A-Za-z0-9._,\s-]*\]")
_EXACT_VERSION_RE = re.compile(r"^===?\s*([A-Za-z0-9][A-Za-z0-9._+!-]*)$")
_HASH_RE = re.compile(r"^(sha256|sha384|sha512):([0-9a-fA-F]+)$")


class LockfileAuditError(ValueError):
    """Raised for invalid arguments (for example, non-text lock input)."""


@dataclass(frozen=True, slots=True)
class LockEntry:
    """One requirement line from a lock file.

    ``version`` is set only for a single exact ``==``/``===`` pin without
    wildcards; otherwise it is ``None`` and the entry is unpinned.
    """

    name: str
    normalized_name: str
    version: str | None
    specifier: str
    hashes: tuple[str, ...]
    line_no: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def has_hashes(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True, slots=True)
class MalformedLine:
    """A non-blank, non-comment line that could not be parsed."""

    line_no: int
    reason: str


@dataclass(frozen=True, slots=True)
class DuplicatePackage:
    """A normalized package name that occurs on more than one line."""

    normalized_name: str
    versions: tuple[str | None, ...]
    line_numbers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class HashCoverage:
    """Count of entries with hashes. ``ratio`` is 0.0 when there are no entries."""

    total: int
    hashed: int
    ratio: float


@dataclass(frozen=True, slots=True)
class LockfileAuditReport:
    entries: tuple[LockEntry, ...]
    malformed: tuple[MalformedLine, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicatePackage, ...]
    coverage: HashCoverage
    issues: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not (self.malformed or self.unpinned or self.duplicates) and all(
            e.has_hashes for e in self.entries
        )


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise LockfileAuditError("package name must be a string")
    return re.sub(r"[-_.]+", "-", name).lower()


def _require_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise LockfileAuditError(f"{what} must be a str, got {type(value).__name__}")
    return value


def _strip_comment(line: str) -> str:
    # A comment starts at "#" at line start or after whitespace (pip rules).
    match = re.search(r"(^|\s)#", line)
    return line[: match.start()] if match else line


def _parse_line(line_no: int, body: str) -> LockEntry | MalformedLine:
    tokens = body.split()
    head = tokens[0]
    if head.startswith("-"):
        return MalformedLine(line_no, "option lines are not supported in a lock file")
    if "@" in head or "://" in body:
        return MalformedLine(line_no, "direct URL references are not supported")

    name_match = _NAME_PREFIX_RE.match(head)
    if name_match is None:
        return MalformedLine(line_no, "requirement has no valid package name")
    name = name_match.group(0)
    rest = head[len(name) :]
    if rest.startswith("["):
        extras = _EXTRAS_RE.match(rest)
        if extras is None:
            return MalformedLine(line_no, "malformed extras list")
        rest = rest[extras.end() :]

    specifier_parts = [rest] if rest else []
    hashes: list[str] = []
    for token in tokens[1:]:
        if token.startswith("--hash="):
            hash_match = _HASH_RE.match(token[len("--hash=") :])
            if hash_match is None:
                return MalformedLine(line_no, "malformed --hash option")
            algo, digest = hash_match.group(1), hash_match.group(2)
            if len(digest) != SUPPORTED_HASH_ALGORITHMS[algo]:
                return MalformedLine(line_no, f"{algo} digest has wrong length")
            hashes.append(f"{algo}:{digest.lower()}")
        elif token.startswith("-"):
            return MalformedLine(line_no, "unsupported option in requirement line")
        else:
            specifier_parts.append(token)

    specifier = "".join(specifier_parts).strip()
    if specifier and not re.match(r"^(===?|~=|!=|<=|>=|<|>)", specifier):
        return MalformedLine(line_no, "unrecognized version specifier")
    if specifier and not re.match(r"^[0-9A-Za-z.*,<>=!~+\s_-]*$", specifier):
        return MalformedLine(line_no, "malformed version specifier")

    version: str | None = None
    exact = _EXACT_VERSION_RE.match(specifier)
    if exact and "*" not in specifier and "," not in specifier:
        version = exact.group(1)

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        specifier=specifier,
        hashes=tuple(hashes),
        line_no=line_no,
    )


def parse_lockfile(text: str) -> tuple[tuple[LockEntry, ...], tuple[MalformedLine, ...]]:
    """Parse lock text into ``(entries, malformed)``, both in file order.

    Blank lines and comment lines are skipped. Line numbers are 1-based.
    """
    _require_text(text, "lock text")
    entries: list[LockEntry] = []
    malformed: list[MalformedLine] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        body = _strip_comment(raw).strip()
        if not body:
            continue
        if "\x00" in body:
            malformed.append(MalformedLine(line_no, "line contains a NUL character"))
            continue
        parsed = _parse_line(line_no, body)
        if isinstance(parsed, LockEntry):
            entries.append(parsed)
        else:
            malformed.append(parsed)
    return tuple(entries), tuple(malformed)


def _checked_entries(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    items = tuple(entries)
    for item in items:
        if not isinstance(item, LockEntry):
            raise LockfileAuditError(
                f"entries must be LockEntry objects, got {type(item).__name__}"
            )
    return items


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Entries lacking a single exact ``==`` version, sorted by name then line."""
    items = _checked_entries(entries)
    unpinned = [e for e in items if not e.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line_no)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicatePackage, ...]:
    """Normalized names appearing on more than one line, sorted by name."""
    items = _checked_entries(entries)
    groups: dict[str, list[LockEntry]] = {}
    for entry in items:
        groups.setdefault(entry.normalized_name, []).append(entry)
    result = []
    for norm in sorted(groups):
        group = sorted(groups[norm], key=lambda e: e.line_no)
        if len(group) > 1:
            result.append(
                DuplicatePackage(
                    normalized_name=norm,
                    versions=tuple(e.version for e in group),
                    line_numbers=tuple(e.line_no for e in group),
                )
            )
    return tuple(result)


def hash_coverage(entries: Iterable[LockEntry]) -> HashCoverage:
    """Share of entries that carry at least one hash. Empty input gives ratio 0.0."""
    items = _checked_entries(entries)
    total = len(items)
    hashed = sum(1 for e in items if e.has_hashes)
    ratio = hashed / total if total else 0.0
    return HashCoverage(total=total, hashed=hashed, ratio=ratio)


def audit_lockfile(text: str) -> LockfileAuditReport:
    """Parse ``text`` and run every check, returning a deterministic report."""
    entries, malformed = parse_lockfile(text)
    unpinned = find_unpinned(entries)
    duplicates = find_duplicates(entries)
    coverage = hash_coverage(entries)
    issues: list[str] = []
    for bad in malformed:
        issues.append(f"line {bad.line_no}: {bad.reason}")
    for entry in unpinned:
        issues.append(f"line {entry.line_no}: {entry.normalized_name} is not pinned with ==")
    for dup in duplicates:
        lines = ", ".join(str(n) for n in dup.line_numbers)
        issues.append(f"duplicate package {dup.normalized_name} on lines {lines}")
    for entry in entries:
        if not entry.has_hashes:
            issues.append(f"line {entry.line_no}: {entry.normalized_name} has no --hash")
    return LockfileAuditReport(
        entries=entries,
        malformed=malformed,
        unpinned=unpinned,
        duplicates=duplicates,
        coverage=coverage,
        issues=tuple(issues),
    )
