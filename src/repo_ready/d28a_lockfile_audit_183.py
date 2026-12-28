"""Pure, line-based audit of ``requirements.lock`` content (variant d28a-183).

``parse_lock_lines`` turns raw lock-file lines into ``LockEntry`` records and
``audit_lock_lines`` summarises them as a ``LockAuditReport``:

- requirements not pinned to one exact version (``==`` or ``===``);
- packages listed more than once, compared by PEP 503 normalised name;
- the ratio of requirements carrying at least one ``--hash=`` option.

Blank lines and ``#`` comments are ignored and a trailing backslash joins a
line with the next one, as pip does. Any other option (``-e``, ``--index-url``
and so on) or an unparsable requirement raises ``LockfileParseError`` naming
the 1-based line number. Error messages never echo the offending line, which
may carry credentials. The module performs no I/O and has no side effects.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

HASH_OPTION = "--hash="
SUPPORTED_HASH_ALGORITHMS = ("sha256", "sha384", "sha512")
_HASH_HEX_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[\s*[A-Za-z0-9._,\s-]*\])?"
    r"\s*(?P<spec>[<>=!~][^;]*?)?"
    r"\s*(?:;.*)?$"
)
_EXACT_PIN_RE = re.compile(r"^===?\s*(?P<version>[A-Za-z0-9][A-Za-z0-9.+!_-]*)$")
_NORMALIZE_RE = re.compile(r"[-_.]+")
_HEX_RE = re.compile(r"^[0-9a-f]+$")


class LockfileParseError(ValueError):
    """Raised when lock-file input is not a sequence of well-formed lines."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement from a lock file.

    ``version`` is the exact pinned version, or ``None`` when the requirement
    is not pinned with ``==``/``===``. ``line`` is the 1-based line on which
    the requirement starts.
    """

    name: str
    normalized_name: str
    version: str | None
    hashes: tuple[str, ...]
    line: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def is_hashed(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class DuplicatePackage:
    """A normalised package name that appears on more than one line."""

    normalized_name: str
    lines: tuple[int, ...]


@dataclass(frozen=True)
class LockAuditReport:
    """Summary of a lock file; every tuple has a deterministic order.

    ``entries`` keeps file order; ``unpinned`` and ``duplicates`` are sorted
    by normalised name, then line. ``hash_coverage`` is ``0.0`` for an empty
    lock file so that no input is reported as fully hashed.
    """

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicatePackage, ...]
    hashed_count: int
    hash_coverage: float

    @property
    def total(self) -> int:
        return len(self.entries)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a package name."""
    if not isinstance(name, str):
        raise TypeError(f"package name must be a str, got {type(name).__name__}")
    if not name.strip():
        raise ValueError("package name must not be empty")
    return _NORMALIZE_RE.sub("-", name.strip()).lower()


def parse_lock_lines(lines: Sequence[str]) -> tuple[LockEntry, ...]:
    """Parse lock-file lines into entries in file order."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of str, not a single string")
    entries: list[LockEntry] = []
    for start, logical in _logical_lines(lines):
        entries.append(_parse_requirement(logical, start))
    return tuple(entries)


def audit_lock_lines(lines: Sequence[str]) -> LockAuditReport:
    """Parse ``lines`` and report unpinned, duplicate and hash coverage data."""
    entries = parse_lock_lines(lines)
    return audit_entries(entries)


def audit_entries(entries: Sequence[LockEntry]) -> LockAuditReport:
    """Build a report from already parsed entries."""
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise TypeError("entries must be a sequence of LockEntry")
    for index, entry in enumerate(entries):
        if not isinstance(entry, LockEntry):
            raise TypeError(f"entries[{index}] must be a LockEntry, got {type(entry).__name__}")

    ordered = tuple(entries)
    unpinned = tuple(
        sorted((e for e in ordered if not e.is_pinned), key=lambda e: (e.normalized_name, e.line))
    )

    lines_by_name: dict[str, list[int]] = {}
    for entry in ordered:
        lines_by_name.setdefault(entry.normalized_name, []).append(entry.line)
    duplicates = tuple(
        DuplicatePackage(name, tuple(sorted(found)))
        for name, found in sorted(lines_by_name.items())
        if len(found) > 1
    )

    hashed_count = sum(1 for e in ordered if e.is_hashed)
    coverage = hashed_count / len(ordered) if ordered else 0.0
    return LockAuditReport(
        entries=ordered,
        unpinned=unpinned,
        duplicates=duplicates,
        hashed_count=hashed_count,
        hash_coverage=coverage,
    )


def _logical_lines(lines: Sequence[str]) -> list[tuple[int, str]]:
    """Strip comments, join continuations and drop blank lines."""
    logical: list[tuple[int, str]] = []
    pending: list[str] = []
    pending_start = 0
    for number, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise TypeError(f"line {number} must be a str, got {type(raw).__name__}")
        stripped = raw.rstrip("\r\n")
        if "\n" in stripped or "\r" in stripped:
            raise LockfileParseError(f"line {number}: embedded newline in a single line")
        text = _COMMENT_RE.sub("", stripped).rstrip()
        if not pending:
            pending_start = number
        continued = text.endswith("\\")
        if continued:
            text = text[:-1]
        pending.append(text)
        if continued:
            continue
        joined = " ".join(pending).strip()
        pending = []
        if joined:
            logical.append((pending_start, joined))
    if pending:
        raise LockfileParseError(f"line {pending_start}: line continuation at end of input")
    return logical


def _parse_requirement(text: str, line: int) -> LockEntry:
    requirement_parts: list[str] = []
    hashes: list[str] = []
    for token in text.split():
        if token.startswith(HASH_OPTION):
            hashes.append(_parse_hash(token[len(HASH_OPTION):], line))
        elif token.startswith("-"):
            raise LockfileParseError(f"line {line}: unsupported option; only {HASH_OPTION} is allowed")
        elif hashes:
            raise LockfileParseError(f"line {line}: requirement text must precede {HASH_OPTION} options")
        else:
            requirement_parts.append(token)

    if not requirement_parts:
        raise LockfileParseError(f"line {line}: hash options without a requirement")
    match = _REQUIREMENT_RE.match(" ".join(requirement_parts))
    if match is None:
        raise LockfileParseError(f"line {line}: malformed requirement")

    name = match.group("name")
    spec = (match.group("spec") or "").strip()
    pin = _EXACT_PIN_RE.match(spec)
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=pin.group("version") if pin else None,
        hashes=tuple(hashes),
        line=line,
    )


def _parse_hash(value: str, line: int) -> str:
    algorithm, sep, digest = value.partition(":")
    if not sep or algorithm not in _HASH_HEX_LENGTHS:
        supported = ", ".join(SUPPORTED_HASH_ALGORITHMS)
        raise LockfileParseError(f"line {line}: hash must be <algorithm>:<hex> with algorithm in {supported}")
    digest = digest.lower()
    if len(digest) != _HASH_HEX_LENGTHS[algorithm] or not _HEX_RE.match(digest):
        raise LockfileParseError(
            f"line {line}: {algorithm} digest must be {_HASH_HEX_LENGTHS[algorithm]} hex characters"
        )
    return f"{algorithm}:{digest}"
