"""Pure, stdlib-only audit of ``requirements.lock`` lines (variant d28a-073).

``audit_lock_lines`` parses requirement lines and reports:

- unpinned packages: requirements not pinned to one exact version with
  ``==``/``===`` (no specifier, ranges, exclusions or ``*`` wildcards);
- duplicate packages: one canonical package name declared on several lines;
- hash coverage: the share of requirements carrying at least one ``--hash=``.

Blank lines, ``#`` comments and pip option lines (``--index-url`` and the like)
are skipped; backslash continuations are joined and reported at their first
line. Malformed requirements raise ``LockfileParseError`` naming the 1-based
line and the reason, never echoing the raw line, which may carry credentials.
Nothing is read from disk and no global state is touched.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

HASH_DIGEST_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
EXACT_OPERATORS = ("==", "===")

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?"
    r"\s*(?P<spec>.*)$"
)
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CLAUSE_RE = re.compile(r"^(?P<op>===|==|~=|!=|<=|>=|<|>)\s*(?P<version>[A-Za-z0-9.*+!_-]+)$")
_HASH_RE = re.compile(r"^--hash=(?P<algorithm>[a-z0-9]+):(?P<digest>[0-9a-f]+)$")
_SEPARATOR_RE = re.compile(r"[-_.]+")


class LockfileParseError(ValueError):
    """A requirement line that cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement.

    ``name`` is the canonical (PEP 503) package name, ``specifier`` the
    normalized comma-joined version clauses (``""`` when absent), ``version``
    the exact pinned version or ``None``, and ``hashes`` the sorted, unique
    ``algorithm:digest`` strings.
    """

    line: int
    name: str
    specifier: str
    version: str | None
    hashes: tuple[str, ...]
    marker: str | None = None

    @property
    def pinned(self) -> bool:
        return self.version is not None

    @property
    def hashed(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class LockAudit:
    """Audit summary; every name tuple is sorted and free of repeats.

    ``hash_coverage`` is ``hashed_count / total`` and ``1.0`` for an empty lock,
    which has nothing left uncovered.
    """

    entries: tuple[LockEntry, ...]
    unpinned: tuple[str, ...]
    unhashed: tuple[str, ...]
    duplicates: tuple[str, ...]
    hashed_count: int
    hash_coverage: float

    @property
    def total(self) -> int:
        return len(self.entries)


def canonical_name(name: str) -> str:
    """Return the PEP 503 normalized form of a package name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    if not _NAME_RE.match(name):
        raise ValueError("name must be a valid package name")
    return _SEPARATOR_RE.sub("-", name).lower()


def parse_lock_line(line: str, lineno: int = 1) -> LockEntry | None:
    """Parse one logical line; return ``None`` for blanks, comments and pip options."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if isinstance(lineno, bool) or not isinstance(lineno, int) or lineno < 1:
        raise ValueError("lineno must be a positive int")
    if "\n" in line or "\r" in line:
        raise LockfileParseError(lineno, "line contains a line break")

    text = _COMMENT_RE.sub("", line).strip()
    if not text or text.startswith("-"):
        return None

    requirement, _, options = text.partition(" --")
    options = f"--{options}" if options else ""
    hashes = _parse_hashes(options.split(), lineno)

    requirement, has_marker, marker = requirement.partition(";")
    marker = marker.strip()
    if has_marker and not marker:
        raise LockfileParseError(lineno, "empty environment marker")

    match = _REQUIREMENT_RE.match(requirement.strip())
    if match is None:
        raise LockfileParseError(lineno, "missing or invalid package name")
    extras = match.group("extras")
    if extras is not None and not all(_NAME_RE.match(extra.strip()) for extra in extras.split(",")):
        raise LockfileParseError(lineno, "invalid extras")

    specifier, version = _parse_specifier(match.group("spec").strip(), lineno)
    return LockEntry(
        line=lineno,
        name=canonical_name(match.group("name")),
        specifier=specifier,
        version=version,
        hashes=hashes,
        marker=marker or None,
    )


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse physical lines in order, joining backslash continuations."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not a single string")

    entries: list[LockEntry] = []
    buffer: list[str] = []
    start = 1
    for lineno, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise TypeError(f"line {lineno} must be a str, got {type(raw).__name__}")
        if not buffer:
            start = lineno
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            buffer.append(stripped[:-1])
            continue
        buffer.append(raw)
        entries.extend(_parse_joined(buffer, start))
        buffer = []
    if buffer:
        raise LockfileParseError(start, "line continuation has no following line")
    return tuple(entries)


def audit_lock_lines(lines: Iterable[str]) -> LockAudit:
    """Parse ``lines`` and summarize pinning, duplicates and hash coverage."""
    entries = parse_lock_lines(lines)
    counts = Counter(entry.name for entry in entries)
    hashed_count = sum(1 for entry in entries if entry.hashed)
    return LockAudit(
        entries=entries,
        unpinned=tuple(sorted({entry.name for entry in entries if not entry.pinned})),
        unhashed=tuple(sorted({entry.name for entry in entries if not entry.hashed})),
        duplicates=tuple(sorted(name for name, count in counts.items() if count > 1)),
        hashed_count=hashed_count,
        hash_coverage=hashed_count / len(entries) if entries else 1.0,
    )


def _parse_joined(parts: list[str], lineno: int) -> list[LockEntry]:
    entry = parse_lock_line(" ".join(part.strip() for part in parts), lineno)
    return [] if entry is None else [entry]


def _parse_hashes(tokens: list[str], lineno: int) -> tuple[str, ...]:
    hashes: set[str] = set()
    for token in tokens:
        if not token.startswith("--hash="):
            raise LockfileParseError(lineno, "only --hash= options may follow a requirement")
        match = _HASH_RE.match(token)
        if match is None:
            raise LockfileParseError(lineno, "hash must look like --hash=<algorithm>:<lowercase hex digest>")
        algorithm, digest = match.group("algorithm", "digest")
        expected = HASH_DIGEST_LENGTHS.get(algorithm)
        if expected is None:
            raise LockfileParseError(lineno, f"unsupported hash algorithm {algorithm!r}")
        if len(digest) != expected:
            raise LockfileParseError(lineno, f"{algorithm} digest must have {expected} hex characters")
        hashes.add(f"{algorithm}:{digest}")
    return tuple(sorted(hashes))


def _parse_specifier(spec: str, lineno: int) -> tuple[str, str | None]:
    """Return the normalized specifier and the exact pinned version, if any."""
    if not spec:
        return "", None
    if spec.startswith("@"):
        raise LockfileParseError(lineno, "direct references are not supported")
    clauses: list[tuple[str, str]] = []
    for clause in spec.split(","):
        match = _CLAUSE_RE.match(clause.strip())
        if match is None:
            raise LockfileParseError(lineno, "invalid version specifier")
        clauses.append((match.group("op"), match.group("version")))
    normalized = ",".join(op + version for op, version in clauses)
    if len(clauses) == 1:
        op, version = clauses[0]
        if op in EXACT_OPERATORS and "*" not in version:
            return normalized, version
    return normalized, None
