"""Pure, stdlib-only audit of ``requirements.lock`` lines (variant d28a-143).

``parse_lock_lines`` turns lock-file lines into ``LockEntry`` records and
``audit_lock_lines`` summarises them as a ``LockAudit``:

- unpinned packages: requirements not pinned to one exact version with
  ``==``/``===`` (no specifier, ranges, wildcards);
- duplicate packages: names (normalized per PEP 503) declared more than once;
- hash coverage: the ratio of requirements carrying at least one ``--hash=``.

Blank lines and ``#`` comments are ignored and backslash continuations are
joined. Anything else that is not a well-formed requirement raises
``LockfileParseError`` naming the 1-based line. Error messages never echo the
offending text, which may carry credentials. No I/O is performed.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

HASH_ALGORITHMS = {"sha256": 64, "sha384": 96, "sha512": 128}

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?"
    r"\s*(?P<spec>[^;]*?)"
    r"\s*(?:;(?P<marker>.*))?$"
)
_EXTRA_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CLAUSE_RE = re.compile(r"^(?P<op>===|==|!=|~=|<=|>=|<|>)\s*(?P<version>[A-Za-z0-9][A-Za-z0-9.+!_*-]*)$")
_HASH_RE = re.compile(r"^--hash=(?P<algorithm>[a-z0-9]+):(?P<digest>[0-9a-f]+)$")


class LockfileParseError(ValueError):
    """Raised when a lock line is not a well-formed requirement record."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class LockEntry:
    """One requirement record starting at 1-based ``line``.

    ``version`` is the exact pinned version, or ``None`` when the requirement
    is unpinned. ``hashes`` holds sorted, deduplicated ``algorithm:digest`` pairs.
    """

    line: int
    name: str
    specifier: str
    version: str | None
    hashes: tuple[str, ...]

    @property
    def pinned(self) -> bool:
        return self.version is not None

    @property
    def hashed(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class LockAudit:
    """Summary of parsed entries; name tuples are sorted and deduplicated."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[str, ...]
    duplicates: tuple[str, ...]
    hashed_count: int

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def hash_coverage(self) -> float:
        """Return ``hashed_count / total`` in ``[0.0, 1.0]``; ``1.0`` when there are no entries."""
        return self.hashed_count / self.total if self.entries else 1.0

    def meets_hash_coverage(self, minimum: float) -> bool:
        """Return whether ``hash_coverage`` is at least ``minimum`` (a number in ``[0, 1]``)."""
        if isinstance(minimum, bool) or not isinstance(minimum, (int, float)):
            raise TypeError(f"minimum must be a number, got {type(minimum).__name__}")
        if not 0.0 <= minimum <= 1.0:
            raise ValueError(f"minimum must be between 0 and 1, got {minimum!r}")
        return self.hash_coverage >= minimum


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse lock-file lines into entries ordered by line number."""
    return tuple(_parse_record(lineno, text) for lineno, text in _logical_lines(_validated(lines)))


def audit_lock_lines(lines: Iterable[str]) -> LockAudit:
    """Parse ``lines`` and report unpinned packages, duplicates and hash coverage."""
    entries = parse_lock_lines(lines)
    counts = Counter(entry.name for entry in entries)
    return LockAudit(
        entries=entries,
        unpinned=tuple(sorted({entry.name for entry in entries if not entry.pinned})),
        duplicates=tuple(sorted(name for name, count in counts.items() if count > 1)),
        hashed_count=sum(1 for entry in entries if entry.hashed),
    )


def _validated(lines: Iterable[str]) -> list[str]:
    """Return ``lines`` as a list after checking it is an iterable of single-line strings."""
    if isinstance(lines, (str, bytes, bytearray)):
        raise TypeError("lines must be an iterable of strings, not a single string or bytes")
    try:
        items = list(lines)
    except TypeError:
        raise TypeError(f"lines must be an iterable of strings, got {type(lines).__name__}") from None
    validated: list[str] = []
    for lineno, item in enumerate(items, start=1):
        if not isinstance(item, str):
            raise TypeError(f"line {lineno}: expected str, got {type(item).__name__}")
        line = item.rstrip("\r\n")
        if "\n" in line or "\r" in line:
            raise LockfileParseError(lineno, "embedded line break")
        validated.append(line)
    return validated


def _logical_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Join backslash continuations and strip comments, keeping each start line."""
    logical: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for lineno, raw in enumerate(lines, start=1):
        if not buffer:
            start = lineno
        line = _COMMENT_RE.sub("", raw).rstrip()
        if line.endswith("\\"):
            buffer.append(line[:-1])
            continue
        buffer.append(line)
        logical.append((start, " ".join(buffer).strip()))
        buffer = []
    if buffer:
        raise LockfileParseError(start, "unterminated line continuation")
    return [(lineno, text) for lineno, text in logical if text]


def _parse_record(lineno: int, text: str) -> LockEntry:
    """Parse one logical line ``requirement [--hash=algorithm:digest ...]``."""
    if text.startswith("-"):
        raise LockfileParseError(lineno, "pip options are not supported in lock records")
    requirement, _, options = text.partition(" --")
    hashes = _parse_hashes(lineno, f"--{options}".split() if options else [])

    match = _REQUIREMENT_RE.match(requirement.strip())
    if match is None:
        raise LockfileParseError(lineno, "invalid package name")
    extras = match.group("extras")
    if extras is not None and not all(_EXTRA_RE.match(extra.strip()) for extra in extras.split(",")):
        raise LockfileParseError(lineno, "invalid extras")
    marker = match.group("marker")
    if marker is not None and not marker.strip():
        raise LockfileParseError(lineno, "empty environment marker")

    specifier = re.sub(r"\s+", "", match.group("spec"))
    return LockEntry(
        line=lineno,
        name=normalize_name(match.group("name")),
        specifier=specifier,
        version=_exact_version(lineno, specifier),
        hashes=hashes,
    )


def _parse_hashes(lineno: int, tokens: list[str]) -> tuple[str, ...]:
    """Validate ``--hash=algorithm:digest`` tokens and return sorted unique pairs."""
    hashes: set[str] = set()
    for token in tokens:
        match = _HASH_RE.match(token)
        if match is None:
            raise LockfileParseError(lineno, "expected only --hash=algorithm:hexdigest options")
        algorithm, digest = match.group("algorithm", "digest")
        expected = HASH_ALGORITHMS.get(algorithm)
        if expected is None:
            raise LockfileParseError(lineno, f"unsupported hash algorithm {algorithm!r}")
        if len(digest) != expected:
            raise LockfileParseError(lineno, f"{algorithm} digest must be {expected} hex characters")
        hashes.add(f"{algorithm}:{digest}")
    return tuple(sorted(hashes))


def _exact_version(lineno: int, specifier: str) -> str | None:
    """Validate ``specifier`` and return its exact pinned version, if any."""
    if not specifier:
        return None
    clauses = [_CLAUSE_RE.match(clause) for clause in specifier.split(",")]
    if not all(clauses):
        raise LockfileParseError(lineno, "invalid version specifier")
    if len(clauses) == 1 and clauses[0].group("op") in ("==", "===") and "*" not in clauses[0].group("version"):
        return clauses[0].group("version")
    return None
