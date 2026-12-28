"""Stdlib-only, side-effect-free audit of ``requirements.lock`` text (variant d28a-153).

The public API works on strings and sequences of lines; it never touches the
filesystem, the network or subprocesses.

- :func:`parse_lock_lines` turns lines into :class:`LockEntry` records, raising
  :class:`LockfileFormatError` (with a 1-based line number) for malformed lines.
- :func:`find_unpinned` lists entries not pinned to one exact version with ``==``/``===``.
- :func:`find_duplicates` groups entries whose PEP 503 canonical names repeat.
- :func:`hash_coverage` reports how many entries carry at least one ``--hash=``.
- :func:`audit_lock_text` combines the above into a :class:`LockAudit`.

All outputs are tuples sorted deterministically, so equal inputs give equal results.
Error messages name the line number and the package, never the raw line, because
lock lines may carry index URLs with credentials.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "LockEntry",
    "DuplicateGroup",
    "HashCoverage",
    "LockAudit",
    "LockfileFormatError",
    "canonical_name",
    "parse_lock_lines",
    "parse_lock_text",
    "find_unpinned",
    "find_duplicates",
    "hash_coverage",
    "audit_lock_text",
]

_NAME_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)(?![A-Za-z0-9._-])")
_EXACT_RE = re.compile(r"^===?\s*([^\s*,;<>=!~]+)$")
_HASH_RE = re.compile(r"^--hash=([A-Za-z0-9_-]+):([0-9A-Fa-f]+)$")
_CANON_SEP_RE = re.compile(r"[-_.]+")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


class LockfileFormatError(ValueError):
    """Raised for invalid input types or malformed lock lines."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement line from a lock file.

    ``version`` is ``None`` when the requirement is not pinned with ``==``/``===``
    to a single exact version; ``specifier`` keeps the raw (trimmed) specifier text.
    ``hashes`` are the ``algorithm:digest`` strings in file order.
    ``line`` is the 1-based line number where the requirement starts.
    """

    name: str
    version: str | None
    specifier: str
    hashes: tuple[str, ...]
    line: int

    @property
    def canonical(self) -> str:
        return canonical_name(self.name)

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def is_hashed(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicateGroup:
    """Entries sharing one PEP 503 canonical name, listed by their line numbers."""

    canonical: str
    lines: tuple[int, ...]


@dataclass(frozen=True)
class HashCoverage:
    """Count of entries with at least one hash.

    ``ratio`` is ``hashed / total`` in ``[0.0, 1.0]``; an empty lock has ratio ``1.0``
    (no entry lacks a hash).
    """

    total: int
    hashed: int
    ratio: float


@dataclass(frozen=True)
class LockAudit:
    """Full audit result for one lock file."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    coverage: HashCoverage
    issues: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.unpinned and not self.duplicates and self.coverage.hashed == self.coverage.total


def canonical_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    if not isinstance(name, str):
        raise LockfileFormatError(f"package name must be str, not {type(name).__name__}")
    if not name or not _NAME_RE.match(name) or _NAME_RE.match(name).group(1) != name:
        raise LockfileFormatError(f"invalid package name: {name!r}")
    return _CANON_SEP_RE.sub("-", name).lower()


def _logical_lines(lines: Sequence[str]) -> list[tuple[int, str]]:
    """Join backslash continuations; return (starting line number, text) pairs."""
    result: list[tuple[int, str]] = []
    pending: list[str] = []
    start = 0
    for number, raw in enumerate(lines, start=1):
        text = raw.rstrip("\r\n")
        if not pending:
            start = number
        if text.rstrip().endswith("\\"):
            pending.append(text.rstrip()[:-1])
            continue
        pending.append(text)
        result.append((start, " ".join(part.strip() for part in pending)))
        pending = []
    if pending:
        result.append((start, " ".join(part.strip() for part in pending)))
    return result


def _parse_one(line_no: int, text: str) -> LockEntry | None:
    text = _INLINE_COMMENT_RE.sub("", text).strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("-"):
        raise LockfileFormatError(f"line {line_no}: option lines are not supported in a lock file")
    match = _NAME_RE.match(text)
    if not match:
        raise LockfileFormatError(f"line {line_no}: missing or invalid package name")
    name = match.group(1)
    rest = text[match.end():].strip()

    # Drop environment markers (";" up to the next option), keep any hashes after them.
    marker_free = re.sub(r";.*?(?=\s--|$)", " ", rest)
    tokens = marker_free.split()
    spec_tokens: list[str] = []
    hashes: list[str] = []
    for index, token in enumerate(tokens):
        if token.startswith("--"):
            hash_match = _HASH_RE.match(token)
            if not hash_match:
                raise LockfileFormatError(
                    f"line {line_no}: unsupported option on package {name!r}"
                )
            hashes.append(f"{hash_match.group(1)}:{hash_match.group(2)}")
        else:
            if hashes:
                raise LockfileFormatError(
                    f"line {line_no}: specifier after options on package {name!r}"
                )
            spec_tokens.append(token)
    specifier = " ".join(spec_tokens)
    if specifier and not re.match(r"^[<>=!~]", specifier):
        raise LockfileFormatError(f"line {line_no}: invalid version specifier for package {name!r}")

    exact = _EXACT_RE.match(specifier) if specifier else None
    version = exact.group(1) if exact else None
    return LockEntry(name=name, version=version, specifier=specifier, hashes=tuple(hashes), line=line_no)


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse lock-file lines into entries in file order.

    Blank lines and comments are skipped; backslash continuations are joined.
    Raises :class:`LockfileFormatError` for non-string lines or malformed records.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise LockfileFormatError("lines must be an iterable of str, not a single string")
    materialized: list[str] = []
    for index, item in enumerate(lines, start=1):
        if not isinstance(item, str):
            raise LockfileFormatError(f"line {index}: expected str, not {type(item).__name__}")
        materialized.append(item)
    entries: list[LockEntry] = []
    for line_no, text in _logical_lines(materialized):
        entry = _parse_one(line_no, text)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def parse_lock_text(text: str) -> tuple[LockEntry, ...]:
    """Parse a whole lock file body. Raises :class:`LockfileFormatError` for non-str input."""
    if not isinstance(text, str):
        raise LockfileFormatError(f"lock text must be str, not {type(text).__name__}")
    return parse_lock_lines(text.splitlines())


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Entries not pinned to one exact version, sorted by (canonical name, line)."""
    found = [entry for entry in _checked(entries) if not entry.is_pinned]
    return tuple(sorted(found, key=lambda e: (e.canonical, e.line)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Groups of two or more entries with the same canonical name, sorted by name."""
    groups: dict[str, list[int]] = {}
    for entry in _checked(entries):
        groups.setdefault(entry.canonical, []).append(entry.line)
    return tuple(
        DuplicateGroup(canonical=name, lines=tuple(sorted(lines)))
        for name, lines in sorted(groups.items())
        if len(lines) > 1
    )


def hash_coverage(entries: Iterable[LockEntry]) -> HashCoverage:
    """Count entries carrying at least one hash and the resulting ratio."""
    items = _checked(entries)
    total = len(items)
    hashed = sum(1 for entry in items if entry.is_hashed)
    ratio = 1.0 if total == 0 else hashed / total
    return HashCoverage(total=total, hashed=hashed, ratio=ratio)


def audit_lock_text(text: str) -> LockAudit:
    """Parse ``text`` and run every check; raises :class:`LockfileFormatError` on bad input."""
    entries = parse_lock_text(text)
    unpinned = find_unpinned(entries)
    duplicates = find_duplicates(entries)
    coverage = hash_coverage(entries)
    issues: list[str] = []
    for entry in unpinned:
        issues.append(f"line {entry.line}: package {entry.name!r} is not pinned to an exact version")
    for group in duplicates:
        issues.append(f"duplicate package {group.canonical!r} at lines {', '.join(map(str, group.lines))}")
    for entry in entries:
        if not entry.is_hashed:
            issues.append(f"line {entry.line}: package {entry.name!r} has no --hash")
    return LockAudit(
        entries=entries,
        unpinned=unpinned,
        duplicates=duplicates,
        coverage=coverage,
        issues=tuple(issues),
    )


def _checked(entries: Iterable[LockEntry]) -> list[LockEntry]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise LockfileFormatError("entries must be an iterable of LockEntry")
    items = list(entries)
    for item in items:
        if not isinstance(item, LockEntry):
            raise LockfileFormatError(f"expected LockEntry, not {type(item).__name__}")
    return items
