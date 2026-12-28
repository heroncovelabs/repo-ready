"""Audit pip ``requirements.lock`` files: pins, duplicates and hash coverage.

Pure standard library, no I/O and no side effects.  The entry points are:

- :func:`parse_lock_line` parses one requirement line into a :class:`LockEntry`
  (or ``None`` for blank and comment-only lines);
- :func:`parse_lockfile` parses the text of a whole lock file;
- :func:`find_unpinned` lists entries that lack an exact ``==`` version pin;
- :func:`find_duplicates` groups entries that name the same package;
- :func:`hash_coverage` returns the share of entries carrying at least one hash;
- :func:`audit_lockfile` runs all of the above and returns a :class:`LockfileAudit`.

Accepted line grammar (one requirement per line)::

    name[==version] [--hash=alg:hexdigest]... [# comment]

Package names are compared after PEP 503 normalisation (case-insensitive,
runs of ``-``, ``_`` and ``.`` are equivalent).  Environment markers, extras,
URLs and other pip options are rejected as malformed rather than guessed at.

Malformed input raises :class:`LockfileAuditError` (a ``ValueError``) that
names the line number.  Every result is sorted deterministically: entries keep
file order, unpinned entries and duplicate groups are sorted by normalised name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "HASH_ALGORITHMS",
    "DuplicateGroup",
    "LockEntry",
    "LockfileAudit",
    "LockfileAuditError",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lock_line",
    "parse_lockfile",
]

#: Hash algorithms accepted in ``--hash=alg:hexdigest`` options, with digest lengths.
HASH_ALGORITHMS: dict[str, int] = {"sha256": 64, "sha384": 96, "sha512": 128}

_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._+!-]*[A-Za-z0-9])?$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_SEPARATOR_RE = re.compile(r"[-_.]+")


class LockfileAuditError(ValueError):
    """Raised for malformed lock lines or invalid arguments."""


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement line.

    ``version`` is ``None`` when the line has no ``==`` pin.  ``hashes`` holds
    the ``alg:hexdigest`` strings in file order.  ``line_no`` is 1-based.
    """

    name: str
    version: str | None
    hashes: tuple[str, ...]
    line_no: int

    @property
    def normalized_name(self) -> str:
        return normalize_name(self.name)

    @property
    def is_pinned(self) -> bool:
        return self.version is not None


@dataclass(frozen=True)
class DuplicateGroup:
    """Several entries that name the same package (normalised name)."""

    name: str
    entries: tuple[LockEntry, ...]

    @property
    def line_nos(self) -> tuple[int, ...]:
        return tuple(entry.line_no for entry in self.entries)


@dataclass(frozen=True)
class LockfileAudit:
    """Result of :func:`audit_lockfile`."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    hashed_count: int
    hash_coverage: float

    @property
    def total(self) -> int:
        return len(self.entries)

    @property
    def is_clean(self) -> bool:
        """True when every entry is pinned, hashed and unique."""
        return not self.unpinned and not self.duplicates and self.hashed_count == self.total


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a package name."""
    _require_str(name, "name")
    if not _NAME_RE.match(name):
        raise LockfileAuditError(f"invalid package name: {name!r}")
    return _SEPARATOR_RE.sub("-", name).lower()


def parse_lock_line(line: str, line_no: int = 1) -> LockEntry | None:
    """Parse one lock-file line.

    Returns ``None`` for blank lines and comment-only lines.  Raises
    :class:`LockfileAuditError` for anything that does not match the grammar.
    """
    _require_str(line, "line")
    if isinstance(line_no, bool) or not isinstance(line_no, int) or line_no < 1:
        raise LockfileAuditError(f"line_no must be a positive int, got {line_no!r}")

    where = f"line {line_no}"
    body = line.split("#", 1)[0].strip()
    if not body:
        return None

    tokens = body.split()
    requirement, options = tokens[0], tokens[1:]

    version: str | None
    if "==" in requirement:
        name, _, version = requirement.partition("==")
        if not version:
            raise LockfileAuditError(f"{where}: empty version after '==' in {requirement!r}")
        if not _VERSION_RE.match(version):
            raise LockfileAuditError(f"{where}: invalid version {version!r}")
    else:
        name, version = requirement, None
    if not _NAME_RE.match(name):
        raise LockfileAuditError(f"{where}: invalid package name {name!r}")

    hashes: list[str] = []
    for option in options:
        if not option.startswith("--hash="):
            raise LockfileAuditError(f"{where}: unsupported option {option!r}")
        hashes.append(_check_hash(option[len("--hash="):], where))

    return LockEntry(name=name, version=version, hashes=tuple(hashes), line_no=line_no)


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse the full text of a lock file into entries, in file order."""
    _require_str(text, "text")
    entries: list[LockEntry] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        entry = parse_lock_line(line, line_no)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries without an exact ``==`` pin, sorted by normalised name then line."""
    checked = _check_entries(entries)
    unpinned = [entry for entry in checked if not entry.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line_no)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return groups of two or more entries sharing a normalised name, sorted by name."""
    checked = _check_entries(entries)
    groups: dict[str, list[LockEntry]] = {}
    for entry in checked:
        groups.setdefault(entry.normalized_name, []).append(entry)
    return tuple(
        DuplicateGroup(name=name, entries=tuple(group))
        for name, group in sorted(groups.items())
        if len(group) > 1
    )


def hash_coverage(entries: Iterable[LockEntry]) -> float:
    """Return the fraction of entries with at least one hash, in ``[0.0, 1.0]``.

    An empty input has nothing lacking a hash, so its coverage is ``1.0``.
    """
    checked = _check_entries(entries)
    if not checked:
        return 1.0
    hashed = sum(1 for entry in checked if entry.hashes)
    return hashed / len(checked)


def audit_lockfile(text: str) -> LockfileAudit:
    """Parse ``text`` and compute unpinned entries, duplicates and hash coverage."""
    entries = parse_lockfile(text)
    hashed = sum(1 for entry in entries if entry.hashes)
    return LockfileAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        hashed_count=hashed,
        hash_coverage=hash_coverage(entries),
    )


def _require_str(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise LockfileAuditError(f"{label} must be a str, got {type(value).__name__}")


def _check_hash(token: str, where: str) -> str:
    algorithm, sep, digest = token.partition(":")
    if not sep:
        raise LockfileAuditError(f"{where}: hash must look like alg:hexdigest, got {token!r}")
    if algorithm not in HASH_ALGORITHMS:
        raise LockfileAuditError(f"{where}: unsupported hash algorithm {algorithm!r}")
    expected = HASH_ALGORITHMS[algorithm]
    if len(digest) != expected or not _HEX_RE.match(digest):
        raise LockfileAuditError(
            f"{where}: {algorithm} digest must be {expected} hex characters"
        )
    return f"{algorithm}:{digest.lower()}"


def _check_entries(entries: Iterable[LockEntry]) -> Sequence[LockEntry]:
    if isinstance(entries, (str, bytes)):
        raise LockfileAuditError("entries must be an iterable of LockEntry, not a string")
    checked = list(entries)
    for item in checked:
        if not isinstance(item, LockEntry):
            raise LockfileAuditError(
                f"entries must contain LockEntry objects, got {type(item).__name__}"
            )
    return checked
