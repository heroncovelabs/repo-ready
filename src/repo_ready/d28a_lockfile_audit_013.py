"""Pure, stdlib-only audit of ``requirements.lock`` lines (variant d28a-013).

``parse_lock_line`` turns one requirement record into a :class:`LockEntry`;
``parse_lock_lines`` does the same for a whole file's lines, joining backslash
continuations and skipping blanks and comments; ``audit_lock_lines`` summarises
the result as a :class:`LockAuditReport` with:

- unpinned packages (no exact ``==``/``===`` pin, or a wildcard version);
- duplicate packages (the same PEP 503 normalised name on more than one record);
- hash coverage (the share of records carrying at least one ``--hash=``).

Malformed records raise ``ValueError`` naming the 1-based line; wrong argument
types raise ``TypeError``. Nothing here reads files or has other side effects.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

HASH_HEX_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
EXACT_OPERATORS = ("==", "===")

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?"
    r"\s*(?P<spec>[^;]*?)\s*(?:;\s*(?P<marker>.*\S))?\s*$"
)
_CLAUSE_RE = re.compile(r"^(?P<op>===|==|!=|~=|<=|>=|<|>)\s*(?P<version>[A-Za-z0-9.*+!_-]+)$")
_HASH_RE = re.compile(r"^--hash=(?P<algorithm>[A-Za-z0-9]+):(?P<digest>[0-9a-fA-F]+)$")
_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement record.

    ``version`` is set only for an exact pin; ``specifier`` keeps the raw
    version constraint (``""`` when absent). ``hashes`` are ``algorithm:digest``
    strings in source order with lower-case digests.
    """

    name: str
    normalized_name: str
    specifier: str
    version: str | None
    hashes: tuple[str, ...]
    line: int

    @property
    def pinned(self) -> bool:
        """Whether the record pins one exact, non-wildcard version."""
        return self.version is not None

    @property
    def hashed(self) -> bool:
        """Whether the record carries at least one hash."""
        return bool(self.hashes)


@dataclass(frozen=True)
class LockAuditReport:
    """Summary of a lock file; name tuples are sorted and de-duplicated."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[str, ...]
    duplicates: tuple[str, ...]
    hashed_count: int
    hash_coverage: float

    @property
    def total(self) -> int:
        """Number of requirement records."""
        return len(self.entries)

    @property
    def ok(self) -> bool:
        """True when every record is pinned, unique and hashed."""
        return not self.unpinned and not self.duplicates and self.hashed_count == self.total


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid package name: {name!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock_line(line: str, lineno: int = 1) -> LockEntry | None:
    """Parse one logical lock-file line; return ``None`` for blanks and comments."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if isinstance(lineno, bool) or not isinstance(lineno, int):
        raise TypeError(f"lineno must be an int, got {type(lineno).__name__}")
    if lineno < 1:
        raise ValueError(f"lineno must be >= 1, got {lineno}")

    text = _COMMENT_RE.sub("", line).strip()
    if not text:
        return None
    if text.startswith("-"):
        raise ValueError(f"line {lineno}: unsupported option record")

    requirement, _, options = text.partition(" --")
    options = f"--{options}" if options else ""
    match = _REQUIREMENT_RE.match(requirement.strip())
    if match is None:
        raise ValueError(f"line {lineno}: malformed requirement")

    name = match.group("name")
    specifier = re.sub(r"\s+", "", match.group("spec"))
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        specifier=specifier,
        version=_exact_version(specifier, lineno),
        hashes=_parse_hashes(options, lineno),
        line=lineno,
    )


def parse_lock_lines(lines: Iterable[str]) -> list[LockEntry]:
    """Parse every record in ``lines``, joining ``\\`` continuations, in source order."""
    if isinstance(lines, (str, bytes)):
        raise TypeError("lines must be an iterable of str, not a single string")
    entries: list[LockEntry] = []
    buffer: list[str] = []
    start = 1
    for lineno, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise TypeError(f"line {lineno}: expected str, got {type(raw).__name__}")
        if not buffer:
            start = lineno
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(raw)
        entry = parse_lock_line(" ".join(buffer), start)
        buffer = []
        if entry is not None:
            entries.append(entry)
    if buffer:
        raise ValueError(f"line {start}: line continuation at end of input")
    return entries


def hash_coverage(entries: Iterable[LockEntry]) -> float:
    """Return the share of entries with a hash, in ``[0.0, 1.0]``; ``0.0`` when empty."""
    items = _validated_entries(entries)
    if not items:
        return 0.0
    return sum(1 for entry in items if entry.hashed) / len(items)


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[str, ...]:
    """Return sorted normalised names of entries lacking an exact version pin."""
    return tuple(sorted({e.normalized_name for e in _validated_entries(entries) if not e.pinned}))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[str, ...]:
    """Return sorted normalised names that occur on more than one record."""
    counts = Counter(entry.normalized_name for entry in _validated_entries(entries))
    return tuple(sorted(name for name, count in counts.items() if count > 1))


def audit_lock_lines(lines: Iterable[str]) -> LockAuditReport:
    """Parse ``lines`` and report unpinned, duplicate and hash-coverage results."""
    entries = tuple(parse_lock_lines(lines))
    return LockAuditReport(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        hashed_count=sum(1 for entry in entries if entry.hashed),
        hash_coverage=hash_coverage(entries),
    )


def _validated_entries(entries: Iterable[LockEntry]) -> list[LockEntry]:
    items = list(entries)
    for index, entry in enumerate(items):
        if not isinstance(entry, LockEntry):
            raise TypeError(f"entries[{index}] must be a LockEntry, got {type(entry).__name__}")
    return items


def _exact_version(specifier: str, lineno: int) -> str | None:
    """Validate ``specifier`` and return its version if it is an exact pin."""
    if not specifier:
        return None
    clauses: list[tuple[str, str]] = []
    for clause in specifier.split(","):
        match = _CLAUSE_RE.match(clause)
        if match is None:
            raise ValueError(f"line {lineno}: malformed version specifier {specifier!r}")
        clauses.append((match.group("op"), match.group("version")))
    if len(clauses) != 1:
        return None
    operator, version = clauses[0]
    if operator not in EXACT_OPERATORS or "*" in version:
        return None
    return version


def _parse_hashes(options: str, lineno: int) -> tuple[str, ...]:
    hashes: list[str] = []
    for token in options.split():
        match = _HASH_RE.match(token)
        if match is None:
            raise ValueError(f"line {lineno}: unsupported or malformed option {token.split('=', 1)[0]!r}")
        algorithm = match.group("algorithm").lower()
        digest = match.group("digest").lower()
        expected = HASH_HEX_LENGTHS.get(algorithm)
        if expected is None:
            raise ValueError(f"line {lineno}: unsupported hash algorithm {algorithm!r}")
        if len(digest) != expected:
            raise ValueError(f"line {lineno}: {algorithm} digest must be {expected} hex characters, got {len(digest)}")
        hashes.append(f"{algorithm}:{digest}")
    return tuple(hashes)
