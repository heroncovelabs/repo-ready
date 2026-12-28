"""Pure, stdlib-only audit of pip-style ``requirements.lock`` text.

Variant d28a-093. Parses requirement lines and reports:

- unpinned entries (no exact ``==<version>`` specifier);
- duplicate packages (names compared after PEP 503 normalization);
- hash coverage (fraction of entries carrying at least one ``--hash``).

All functions are pure: no file system, subprocess, network or global state.
Malformed input raises :class:`LockfileParseError` with a 1-based line number.
Output ordering is deterministic and documented on each function.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = [
    "LockfileParseError",
    "LockEntry",
    "DuplicateGroup",
    "LockfileAudit",
    "normalize_name",
    "parse_lock_line",
    "parse_lockfile",
    "find_unpinned",
    "find_duplicates",
    "hash_coverage_ratio",
    "audit_lockfile",
]


class LockfileParseError(ValueError):
    """Raised for malformed lockfile text or records. Carries ``line_number``."""

    def __init__(self, message: str, line_number: Optional[int] = None) -> None:
        self.line_number = line_number
        if line_number is None:
            super().__init__(message)
        else:
            super().__init__(f"line {line_number}: {message}")


@dataclass(frozen=True)
class LockEntry:
    """One requirement record from a lock file.

    ``version`` is ``None`` when the requirement is not pinned with ``==``.
    ``hashes`` is a tuple of ``(algorithm, hex_digest)`` pairs in file order.
    """

    name: str
    version: Optional[str]
    hashes: tuple[tuple[str, str], ...]
    line_number: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def has_hashes(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicateGroup:
    """All entries sharing one normalized package name (two or more)."""

    name: str
    entries: tuple[LockEntry, ...]


@dataclass(frozen=True)
class LockfileAudit:
    """Summary of a lock file audit.

    ``hash_coverage`` is ``with_hashes / total`` (``0.0`` when there are no entries).
    """

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    hash_coverage: float

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def pinned_count(self) -> int:
        return self.total - len(self.unpinned)


_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXTRAS_RE = re.compile(r"\[[A-Za-z0-9._,\s-]*\]")
_VERSION_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._+!-]*[A-Za-z0-9])?")
_HASH_OPTION_RE = re.compile(r"(?:^|\s)--hash=(\S+)")
_HASH_RE = re.compile(r"([a-z0-9]+):([0-9a-fA-F]+)")
_SPEC_RE = re.compile(r"(===|==|~=|!=|<=|>=|<|>)\s*([^;]*)")
_SUPPORTED_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
_NAME_SEP_RE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a package name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise LockfileParseError(f"invalid package name {name!r}")
    return _NAME_SEP_RE.sub("-", name).lower()


def _parse_hash(token: str, line_number: int) -> tuple[str, str]:
    match = _HASH_RE.fullmatch(token)
    if match is None:
        raise LockfileParseError(f"malformed --hash value {token!r}", line_number)
    algorithm, digest = match.group(1), match.group(2).lower()
    expected = _SUPPORTED_HASH_LENGTHS.get(algorithm)
    if expected is None:
        raise LockfileParseError(f"unsupported hash algorithm {algorithm!r}", line_number)
    if len(digest) != expected:
        raise LockfileParseError(
            f"{algorithm} digest must be {expected} hex characters, got {len(digest)}",
            line_number,
        )
    return algorithm, digest


def parse_lock_line(line: str, line_number: int = 1) -> Optional[LockEntry]:
    """Parse one line. Returns ``None`` for blank or comment-only lines.

    Raises :class:`LockfileParseError` for malformed records.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not isinstance(line_number, int) or isinstance(line_number, bool) or line_number < 1:
        raise ValueError("line_number must be a positive int")

    text = line.strip()
    if not text or text.startswith("#"):
        return None
    # Strip an inline comment (a '#' preceded by whitespace).
    text = re.split(r"\s#", text, maxsplit=1)[0].strip()
    if not text:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise LockfileParseError("control characters are not allowed", line_number)

    hashes = []
    for match in _HASH_OPTION_RE.finditer(text):
        hashes.append(_parse_hash(match.group(1), line_number))
    remainder = _HASH_OPTION_RE.sub(" ", text).strip()
    if "--hash" in remainder or remainder.startswith("-"):
        raise LockfileParseError("unsupported option in lock record", line_number)

    # Environment markers after ';' do not affect pinning; ignore them.
    requirement = remainder.split(";", 1)[0].strip()
    name_match = _NAME_RE.match(requirement)
    if name_match is None:
        raise LockfileParseError("missing or invalid package name", line_number)
    name = name_match.group(0)
    rest = requirement[name_match.end():].strip()
    if rest.startswith("["):
        extras = _EXTRAS_RE.match(rest)
        if extras is None:
            raise LockfileParseError("malformed extras list", line_number)
        rest = rest[extras.end():].strip()

    version: Optional[str] = None
    if rest:
        spec = _SPEC_RE.fullmatch(rest)
        if spec is None:
            raise LockfileParseError(f"unrecognized version specifier {rest!r}", line_number)
        operator, value = spec.group(1), spec.group(2).strip()
        if operator == "==" and _VERSION_RE.fullmatch(value):
            version = value
        elif operator in ("==", "===") and not value:
            raise LockfileParseError("empty version after operator", line_number)
        elif operator == "==":
            raise LockfileParseError(f"invalid pinned version {value!r}", line_number)
        # Any other operator (>=, ~=, !=, ranges, ===) is recorded as unpinned.

    return LockEntry(
        name=name,
        version=version,
        hashes=tuple(hashes),
        line_number=line_number,
    )


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse full lock text into entries, in file order. Empty text gives ``()``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        entry = parse_lock_line(line, number)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def _check_entries(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    result = tuple(entries)
    for entry in result:
        if not isinstance(entry, LockEntry):
            raise TypeError(f"expected LockEntry, got {type(entry).__name__}")
    return result


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Entries without an exact ``==`` pin, sorted by (normalized name, line)."""
    unpinned = [e for e in _check_entries(entries) if not e.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (normalize_name(e.name), e.line_number)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Groups of 2+ entries sharing a normalized name, sorted by normalized name.

    Entries inside each group keep file order.
    """
    groups: dict[str, list[LockEntry]] = {}
    for entry in _check_entries(entries):
        groups.setdefault(normalize_name(entry.name), []).append(entry)
    return tuple(
        DuplicateGroup(name=key, entries=tuple(value))
        for key, value in sorted(groups.items())
        if len(value) > 1
    )


def hash_coverage_ratio(entries: Iterable[LockEntry]) -> float:
    """Fraction of entries with at least one hash; ``0.0`` for no entries."""
    items = _check_entries(entries)
    if not items:
        return 0.0
    return sum(1 for e in items if e.has_hashes) / len(items)


def audit_lockfile(text: str) -> LockfileAudit:
    """Parse ``text`` and compute unpinned, duplicate and hash-coverage results."""
    entries = parse_lockfile(text)
    return LockfileAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        hash_coverage=hash_coverage_ratio(entries),
    )
