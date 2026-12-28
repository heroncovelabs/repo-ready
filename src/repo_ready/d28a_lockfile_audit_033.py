"""Lockfile audit for hash-pinned ``requirements.lock`` files (variant d28a-033).

The module parses ``requirements.lock`` text line by line and reports:

* unpinned requirements (anything other than a single exact ``==``/``===``
  version clause, including a missing version),
* duplicate packages (compared by PEP 503 normalized name), and
* hash coverage (share of requirements that carry at least one
  ``--hash=sha256:<64 hex>`` option).

Blank lines and comment lines (``#`` at the start of a line or after
whitespace) are skipped.  Malformed records raise :class:`LockfileError`
with the 1-based line number.  All functions are pure: no file access, no
environment lookups, no global state, and only the standard library is used.
Output ordering is deterministic (see each function's docstring).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DuplicateGroup",
    "HashCoverage",
    "LockEntry",
    "LockfileAudit",
    "LockfileError",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "is_pinned",
    "normalize_name",
    "parse_lock_line",
    "parse_lockfile",
]

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_CLAUSE_RE = re.compile(r"(===|==|~=|!=|<=|>=|<|>)([A-Za-z0-9][A-Za-z0-9.+!_*-]*)")
_HASH_RE = re.compile(r"sha256:[0-9a-fA-F]{64}")
_SEPARATOR_RE = re.compile(r"[-_.]+")
_EXACT_OPERATORS = frozenset({"==", "==="})


class LockfileError(ValueError):
    """Raised when a lockfile record or input is malformed."""


@dataclass(frozen=True, slots=True)
class LockEntry:
    """One requirement line from a lockfile.

    ``specifiers`` holds ``(operator, version)`` pairs in file order; it is
    empty when the requirement has no version clause.  ``hashes`` holds the
    ``sha256:<hex>`` digests in file order.  ``line_number`` is 1-based.
    """

    name: str
    specifiers: tuple[tuple[str, str], ...]
    hashes: tuple[str, ...]
    line_number: int

    @property
    def normalized_name(self) -> str:
        return normalize_name(self.name)

    @property
    def version(self) -> str | None:
        """The exact version when the entry is pinned, otherwise ``None``."""
        if is_pinned(self):
            return self.specifiers[0][1]
        return None


@dataclass(frozen=True, slots=True)
class DuplicateGroup:
    """All entries sharing one normalized package name, in file order."""

    name: str
    entries: tuple[LockEntry, ...]


@dataclass(frozen=True, slots=True)
class HashCoverage:
    """Count of requirements carrying at least one hash.

    ``ratio`` is ``hashed / total`` in ``[0.0, 1.0]``; it is ``0.0`` when
    there are no requirements, so an empty lockfile never reports full
    coverage.
    """

    total: int
    hashed: int
    ratio: float


@dataclass(frozen=True, slots=True)
class LockfileAudit:
    """Combined result of :func:`audit_lockfile`."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    coverage: HashCoverage


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError("name must be a str")
    if not _NAME_RE.fullmatch(name):
        raise LockfileError(f"invalid package name: {name!r}")
    return _SEPARATOR_RE.sub("-", name).lower()


def is_pinned(entry: LockEntry) -> bool:
    """True when the entry has exactly one ``==``/``===`` clause with no wildcard."""
    if len(entry.specifiers) != 1:
        return False
    operator, version = entry.specifiers[0]
    return operator in _EXACT_OPERATORS and "*" not in version


def parse_lock_line(line: str, line_number: int = 1) -> LockEntry | None:
    """Parse one lockfile line.

    Returns ``None`` for blank and comment-only lines.  Raises
    :class:`LockfileError` for malformed records.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    if not isinstance(line_number, int) or isinstance(line_number, bool) or line_number < 1:
        raise ValueError("line_number must be a positive int")

    def fail(reason: str) -> LockfileError:
        return LockfileError(f"line {line_number}: {reason}")

    if "\x00" in line or "\n" in line or "\r" in line:
        raise fail("control characters are not allowed in a record")

    content = line.strip()
    comment = content.find("#")
    if comment == 0:
        return None
    if comment > 0:
        if not content[comment - 1].isspace():
            raise fail("'#' must start a comment after whitespace")
        content = content[:comment].rstrip()
    if not content:
        return None

    tokens = content.split()
    requirement, options = tokens[0], tokens[1:]

    spec_start = len(requirement)
    for index, char in enumerate(requirement):
        if char in "=<>~!":
            spec_start = index
            break
    name, spec_text = requirement[:spec_start], requirement[spec_start:]
    if not _NAME_RE.fullmatch(name):
        raise fail(f"invalid package name: {name!r}")

    specifiers: list[tuple[str, str]] = []
    if spec_text:
        for clause in spec_text.split(","):
            match = _CLAUSE_RE.fullmatch(clause)
            if match is None:
                raise fail(f"invalid version clause: {clause!r}")
            specifiers.append((match.group(1), match.group(2)))

    hashes: list[str] = []
    for option in options:
        if not option.startswith("--hash="):
            raise fail(f"unsupported option: {option!r}")
        digest = option[len("--hash=") :]
        if not _HASH_RE.fullmatch(digest):
            raise fail(f"invalid hash, expected sha256:<64 hex digits>: {digest!r}")
        hashes.append(digest.lower())

    return LockEntry(
        name=name,
        specifiers=tuple(specifiers),
        hashes=tuple(hashes),
        line_number=line_number,
    )


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse a whole lockfile.  Entries are returned in file order."""
    if not isinstance(text, str):
        raise TypeError("lockfile text must be a str")
    entries: list[LockEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        entry = parse_lock_line(line, number)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def find_unpinned(entries: tuple[LockEntry, ...] | list[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries that are not pinned, sorted by (normalized name, line)."""
    unpinned = [entry for entry in _checked(entries) if not is_pinned(entry)]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line_number)))


def find_duplicates(entries: tuple[LockEntry, ...] | list[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return groups of entries sharing a normalized name, sorted by name.

    Only names occurring more than once are reported; entries inside a group
    keep file order.
    """
    groups: dict[str, list[LockEntry]] = {}
    for entry in _checked(entries):
        groups.setdefault(entry.normalized_name, []).append(entry)
    return tuple(
        DuplicateGroup(name=name, entries=tuple(members))
        for name, members in sorted(groups.items())
        if len(members) > 1
    )


def hash_coverage(entries: tuple[LockEntry, ...] | list[LockEntry]) -> HashCoverage:
    """Compute how many entries carry at least one hash."""
    checked = _checked(entries)
    total = len(checked)
    hashed = sum(1 for entry in checked if entry.hashes)
    ratio = hashed / total if total else 0.0
    return HashCoverage(total=total, hashed=hashed, ratio=ratio)


def audit_lockfile(text: str) -> LockfileAudit:
    """Parse ``text`` and run every check."""
    entries = parse_lockfile(text)
    return LockfileAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        coverage=hash_coverage(entries),
    )


def _checked(entries: tuple[LockEntry, ...] | list[LockEntry]) -> tuple[LockEntry, ...]:
    if not isinstance(entries, (tuple, list)):
        raise TypeError("entries must be a tuple or list of LockEntry")
    for entry in entries:
        if not isinstance(entry, LockEntry):
            raise TypeError("entries must contain only LockEntry instances")
    return tuple(entries)
