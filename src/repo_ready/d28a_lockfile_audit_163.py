"""Pure, stdlib-only audit of ``requirements.lock`` lines (variant d28a-163).

``audit_lock_lines`` parses lock-file lines and reports:

- requirements that are not pinned to one exact version with ``==``/``===``;
- packages listed more than once (compared by PEP 503 normalized name);
- the ratio of requirements that carry at least one ``--hash=`` option.

Blank lines and ``#`` comments are ignored and a trailing backslash joins a
line with the next one, as pip does. Any other content that is not a
requirement followed by ``--hash=<algorithm>:<hex digest>`` options raises
``LockfileParseError`` naming the offending 1-based line. Nothing is read from
or written to disk; callers pass the lines in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

HASH_OPTION_PREFIX = "--hash="
HASH_HEX_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}

_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\[[A-Za-z0-9._,-]*\])?"
    r"(?P<specifier>[<>=!~].*)?$"
)
_EXACT_PIN_RE = re.compile(r"^===?(?P<version>[A-Za-z0-9][A-Za-z0-9.+!_-]*)$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_INLINE_COMMENT_RE = re.compile(r"\s#.*$")
_NORMALIZE_RE = re.compile(r"[-_.]+")


class LockfileParseError(ValueError):
    """Raised when a lock line is malformed; the message names the line number."""


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement; ``line_number`` is the 1-based line it starts on."""

    line_number: int
    name: str
    normalized_name: str
    specifier: str
    hashes: tuple[str, ...]

    @property
    def pinned_version(self) -> str | None:
        """Return the exact pinned version, or ``None`` when not pinned."""
        match = _EXACT_PIN_RE.match(self.specifier)
        return match.group("version") if match else None

    @property
    def is_pinned(self) -> bool:
        return self.pinned_version is not None

    @property
    def is_hashed(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class DuplicatePackage:
    """A normalized package name with every line number that declares it."""

    normalized_name: str
    line_numbers: tuple[int, ...]


@dataclass(frozen=True)
class LockAuditReport:
    """Audit result; entries and unpinned keep input order, duplicates sort by name."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicatePackage, ...]
    hashed_count: int

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def hash_coverage(self) -> float:
        """Return hashed entries over all entries in ``[0.0, 1.0]``; ``0.0`` if empty."""
        if not self.entries:
            return 0.0
        return self.hashed_count / len(self.entries)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a package name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    if not name.strip():
        raise ValueError("name must be a non-empty string")
    return _NORMALIZE_RE.sub("-", name.strip()).lower()


def parse_lock_line(line: str, line_number: int = 1) -> LockEntry | None:
    """Parse one logical lock line; return ``None`` for blank or comment-only lines."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        raise TypeError(f"line_number must be an int, got {type(line_number).__name__}")
    if line_number < 1:
        raise ValueError(f"line_number must be >= 1, got {line_number}")

    tokens = _strip_comment(line).split()
    if not tokens:
        return None

    requirement, options = tokens[0], tokens[1:]
    match = _REQUIREMENT_RE.match(requirement)
    if match is None:
        raise LockfileParseError(f"line {line_number}: malformed requirement")

    hashes = tuple(_parse_hash_option(option, line_number) for option in options)
    name = match.group("name")
    return LockEntry(
        line_number=line_number,
        name=name,
        normalized_name=normalize_name(name),
        specifier=match.group("specifier") or "",
        hashes=hashes,
    )


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse lock lines in order, joining backslash continuations."""
    if isinstance(lines, (str, bytes)):
        raise TypeError("lines must be an iterable of str, not a single string")

    entries: list[LockEntry] = []
    pending: list[str] = []
    start = 0
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be a str, got {type(line).__name__}")
        if not pending:
            start = index
        stripped = line.rstrip("\r\n")
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(stripped)
        entry = parse_lock_line(" ".join(pending), start)
        pending = []
        if entry is not None:
            entries.append(entry)

    if pending:
        raise LockfileParseError(f"line {start}: line continuation at end of input")
    return tuple(entries)


def audit_lock_lines(lines: Iterable[str]) -> LockAuditReport:
    """Parse ``lines`` and report unpinned, duplicate and hash-coverage findings."""
    entries = parse_lock_lines(lines)

    lines_by_name: dict[str, list[int]] = {}
    for entry in entries:
        lines_by_name.setdefault(entry.normalized_name, []).append(entry.line_number)

    duplicates = tuple(
        DuplicatePackage(normalized_name=name, line_numbers=tuple(numbers))
        for name, numbers in sorted(lines_by_name.items())
        if len(numbers) > 1
    )
    return LockAuditReport(
        entries=entries,
        unpinned=tuple(entry for entry in entries if not entry.is_pinned),
        duplicates=duplicates,
        hashed_count=sum(1 for entry in entries if entry.is_hashed),
    )


def _strip_comment(line: str) -> str:
    if line.lstrip().startswith("#"):
        return ""
    return _INLINE_COMMENT_RE.sub("", line)


def _parse_hash_option(option: str, line_number: int) -> str:
    if not option.startswith(HASH_OPTION_PREFIX):
        raise LockfileParseError(
            f"line {line_number}: unexpected option; only {HASH_OPTION_PREFIX}<algorithm>:<hex> is allowed"
        )
    algorithm, separator, digest = option[len(HASH_OPTION_PREFIX) :].partition(":")
    if not separator or algorithm not in HASH_HEX_LENGTHS:
        allowed = ", ".join(sorted(HASH_HEX_LENGTHS))
        raise LockfileParseError(f"line {line_number}: hash algorithm must be one of {allowed}")
    expected = HASH_HEX_LENGTHS[algorithm]
    if len(digest) != expected or not _HEX_RE.match(digest):
        raise LockfileParseError(
            f"line {line_number}: {algorithm} digest must be {expected} hexadecimal characters"
        )
    return f"{algorithm}:{digest.lower()}"
