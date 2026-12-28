"""Audit a hash-pinned ``requirements.lock`` file (variant d28a-123).

Pure standard library and side-effect free: nothing touches the filesystem or
the network.  Callers pass the lockfile *text*; :func:`audit_lockfile` returns a
frozen :class:`LockfileAudit` describing:

- ``entries``: every requirement, in file order (:class:`LockEntry`);
- ``unpinned``: entries that are not pinned with an exact ``==`` version,
  sorted by normalized name then line number;
- ``duplicates``: normalized package names that appear more than once,
  sorted by name (:class:`DuplicateGroup`);
- ``hashed_count`` / ``total_count`` / ``hash_coverage``: how many entries
  carry at least one ``--hash=`` option.  ``hash_coverage`` is a ratio in
  ``[0.0, 1.0]``; an empty lockfile has no entries to cover and reports ``0.0``.

Accepted line syntax (one requirement per logical line)::

    name[extra]==version ; marker --hash=sha256:<hex> --hash=sha512:<hex>  # comment

Blank lines and ``#`` comment lines are ignored, and a trailing ``\\`` joins
the next physical line (pip-compile style hash continuations).  Lines that
cannot be parsed raise :class:`LockfileError` with the 1-based line number.
Package names are compared using PEP 503 normalization (case-insensitive,
runs of ``-``, ``_`` and ``.`` are equivalent).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DuplicateGroup",
    "LockEntry",
    "LockfileAudit",
    "LockfileError",
    "audit_lockfile",
    "hash_coverage_ratio",
    "normalize_name",
    "parse_lock_line",
    "parse_lockfile",
]

#: Hash algorithms accepted in ``--hash=<alg>:<hex>`` options, with their hex length.
HASH_ALGORITHM_HEX_LENGTHS: Final[dict[str, int]] = {
    "sha256": 64,
    "sha384": 96,
    "sha512": 128,
}

_NAME_RE: Final = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.!+_-]*$")
_HEX_RE: Final = re.compile(r"^[0-9a-fA-F]+$")
_SPECIFIER_RE: Final = re.compile(r"^(===|==|~=|!=|<=|>=|<|>)\s*([^\s,]+)$")
_SEPARATOR_RE: Final = re.compile(r"[-_.]+")


class LockfileError(ValueError):
    """Raised for malformed lockfile input; the message names the line."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement line from a lockfile.

    ``version`` is the exact version only for an ``==`` pin (no wildcard),
    otherwise ``None``.  ``specifier`` is the version spec as written
    (for example ``"==1.2.3"`` or ``">=1.0"``), empty when no spec is given.
    """

    name: str
    normalized_name: str
    version: str | None
    specifier: str
    hashes: tuple[str, ...]
    line_number: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def is_hashed(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicateGroup:
    """A normalized package name that occurs on several lines."""

    normalized_name: str
    line_numbers: tuple[int, ...]
    versions: tuple[str | None, ...]


@dataclass(frozen=True)
class LockfileAudit:
    """Result of :func:`audit_lockfile`; all sequences are deterministic."""

    entries: tuple[LockEntry, ...] = ()
    unpinned: tuple[LockEntry, ...] = ()
    duplicates: tuple[DuplicateGroup, ...] = ()
    hashed_count: int = 0
    total_count: int = 0
    hash_coverage: float = 0.0


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not _NAME_RE.match(name):
        raise LockfileError(f"invalid package name: {name!r}")
    return _SEPARATOR_RE.sub("-", name).lower()


def hash_coverage_ratio(hashed_count: int, total_count: int) -> float:
    """Return ``hashed_count / total_count`` in ``[0.0, 1.0]``; ``0.0`` when empty."""
    for label, value in (("hashed_count", hashed_count), ("total_count", total_count)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be int, not {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{label} must be >= 0, got {value}")
    if hashed_count > total_count:
        raise ValueError(
            f"hashed_count ({hashed_count}) cannot exceed total_count ({total_count})"
        )
    if total_count == 0:
        return 0.0
    return hashed_count / total_count


def _validate_hash(token: str, line_number: int) -> str:
    algorithm, sep, digest = token.partition(":")
    if not sep:
        raise LockfileError(f"line {line_number}: hash must look like 'sha256:<hex>': {token!r}")
    expected = HASH_ALGORITHM_HEX_LENGTHS.get(algorithm)
    if expected is None:
        raise LockfileError(
            f"line {line_number}: unsupported hash algorithm {algorithm!r}; "
            f"expected one of {', '.join(HASH_ALGORITHM_HEX_LENGTHS)}"
        )
    if len(digest) != expected or not _HEX_RE.match(digest):
        raise LockfileError(
            f"line {line_number}: {algorithm} digest must be {expected} hex characters"
        )
    return f"{algorithm}:{digest.lower()}"


def parse_lock_line(text: str, line_number: int = 1) -> LockEntry | None:
    """Parse one logical lockfile line.

    Returns ``None`` for blank and comment-only lines.  Raises
    :class:`LockfileError` for malformed input.
    """
    if not isinstance(text, str):
        raise TypeError(f"line must be str, not {type(text).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        raise TypeError(f"line_number must be int, not {type(line_number).__name__}")
    if line_number < 1:
        raise ValueError(f"line_number must be >= 1, got {line_number}")

    # Drop inline comments (a '#' at line start or preceded by whitespace).
    body = re.split(r"(?:^|\s)#", text, maxsplit=1)[0].strip()
    if not body:
        return None
    if body.startswith("-"):
        raise LockfileError(f"line {line_number}: option lines are not supported: {body!r}")

    # Hash options come last on the line; split them off before markers.
    spec_and_marker, *hash_chunks = body.split("--hash=")
    hashes: list[str] = []
    for chunk in hash_chunks:
        words = chunk.split()
        if len(words) != 1:
            raise LockfileError(f"line {line_number}: malformed --hash option in {body!r}")
        hashes.append(_validate_hash(words[0], line_number))

    # Environment markers follow ';' and are ignored for auditing.
    requirement = spec_and_marker.partition(";")[0].strip()
    if not requirement:
        raise LockfileError(f"line {line_number}: missing requirement name in {body!r}")

    name_part, bracket, rest = requirement.partition("[")
    if bracket:
        extras, close, after = rest.partition("]")
        after = after.strip()
        if not close or not extras.strip() or (after and after[0] not in "=~!<>"):
            raise LockfileError(f"line {line_number}: malformed extras in {requirement!r}")
        requirement = name_part.strip() + after
    m = re.match(r"^([^<>=!~\s]+)\s*(.*)$", requirement)
    if m is None:
        raise LockfileError(f"line {line_number}: cannot parse requirement {body!r}")
    name, remainder = m.group(1), m.group(2).strip()
    if not _NAME_RE.match(name):
        raise LockfileError(f"line {line_number}: invalid package name: {name!r}")

    specifier = ""
    version: str | None = None
    if remainder:
        sm = _SPECIFIER_RE.match(remainder)
        if sm is None:
            raise LockfileError(f"line {line_number}: invalid version specifier {remainder!r}")
        op, ver = sm.group(1), sm.group(2)
        is_wildcard = "*" in ver
        if not is_wildcard and not _VERSION_RE.match(ver):
            raise LockfileError(f"line {line_number}: invalid version {ver!r}")
        specifier = f"{op}{ver}"
        if op in ("==", "===") and not is_wildcard:
            version = ver

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        specifier=specifier,
        hashes=tuple(hashes),
        line_number=line_number,
    )


def _display_version(entry: LockEntry) -> str | None:
    if entry.version is not None:
        return entry.version
    return entry.specifier or None


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return ``(first_line_number, text)`` pairs."""
    result: list[tuple[int, str]] = []
    pending: list[str] = []
    start = 1
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.rstrip()
        if not pending:
            start = number
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(stripped)
        result.append((start, " ".join(p.strip() for p in pending)))
        pending = []
    if pending:
        result.append((start, " ".join(p.strip() for p in pending)))
    return result


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse full lockfile text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[LockEntry] = []
    for number, logical in _logical_lines(text):
        entry = parse_lock_line(logical, number)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def audit_lockfile(text: str) -> LockfileAudit:
    """Parse lockfile text and report unpinned entries, duplicates and hash coverage."""
    entries = parse_lockfile(text)

    unpinned = tuple(
        sorted(
            (e for e in entries if not e.is_pinned),
            key=lambda e: (e.normalized_name, e.line_number),
        )
    )

    by_name: dict[str, list[LockEntry]] = {}
    for entry in entries:
        by_name.setdefault(entry.normalized_name, []).append(entry)
    duplicates = tuple(
        DuplicateGroup(
            normalized_name=name,
            line_numbers=tuple(e.line_number for e in group),
            versions=tuple(_display_version(e) for e in group),
        )
        for name, group in sorted(by_name.items())
        if len(group) > 1
    )

    hashed = sum(1 for e in entries if e.is_hashed)
    total = len(entries)
    return LockfileAudit(
        entries=entries,
        unpinned=unpinned,
        duplicates=duplicates,
        hashed_count=hashed,
        total_count=total,
        hash_coverage=hash_coverage_ratio(hashed, total),
    )
