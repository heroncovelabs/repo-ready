"""Audit a hash-pinned ``requirements.lock`` file (variant d28a-103).

Pure standard library with no side effects: nothing is read from disk or the
network.  Callers pass the lockfile text in.

Accepted record syntax, one requirement per line::

    name==version --hash=sha256:<hex> [--hash=sha512:<hex> ...]

Blank lines and ``#`` comments (whole-line or trailing, preceded by whitespace)
are ignored.  Any other line that does not fit the syntax raises
:class:`LockfileError` naming the line number.

Public API:

- :func:`parse_lockfile` -> tuple of :class:`LockEntry` in file order;
- :func:`find_unpinned` -> entries that are not pinned with ``==``
  (bare names, other operators, or wildcard versions);
- :func:`find_duplicates` -> canonical package names recorded more than once;
- :func:`hash_coverage` -> :class:`HashCoverage` ratio of entries with hashes;
- :func:`audit_lockfile` -> all of the above in one :class:`LockfileAudit`.

Report tuples are sorted by canonical name, then line number, so output is
deterministic regardless of input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "HASH_LENGTHS",
    "DuplicatePackage",
    "HashCoverage",
    "LockEntry",
    "LockfileAudit",
    "LockfileError",
    "audit_lockfile",
    "canonical_name",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "parse_lockfile",
]

#: Accepted hash algorithms mapped to the hex digest length each produces.
HASH_LENGTHS: dict[str, int] = {"sha256": 64, "sha384": 96, "sha512": 128}

_LINE_RE = re.compile(
    r"""
    (?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)
    (?:\s*(?P<op>===|==|~=|!=|<=|>=|<|>)\s*
        (?P<ver>[A-Za-z0-9*](?:[A-Za-z0-9._+!*-]*[A-Za-z0-9*])?))?
    (?P<hashes>(?:\s+--hash=\S+)*)
    \s*
    """,
    re.VERBOSE,
)
_HASH_RE = re.compile(r"--hash=(?P<alg>[a-z0-9]+):(?P<digest>\S+)")
_HEX_RE = re.compile(r"[0-9a-fA-F]+")
_SEPARATORS_RE = re.compile(r"[-_.]+")


class LockfileError(ValueError):
    """Raised for malformed lockfile text or records."""


@dataclass(frozen=True)
class LockEntry:
    """One parsed requirement line.

    ``operator`` and ``version`` are ``None`` for a bare name.  ``hashes`` holds
    ``(algorithm, lowercase hex digest)`` pairs in the order they were written.
    """

    name: str
    operator: str | None
    version: str | None
    hashes: tuple[tuple[str, str], ...]
    line_number: int

    @property
    def canonical(self) -> str:
        """PEP 503 normalised name used for matching duplicates."""
        return canonical_name(self.name)

    @property
    def pinned(self) -> bool:
        """True only for an exact ``==`` pin without a wildcard."""
        return self.operator == "==" and self.version is not None and "*" not in self.version

    @property
    def has_hashes(self) -> bool:
        return bool(self.hashes)


@dataclass(frozen=True)
class DuplicatePackage:
    """A canonical package name recorded on several lines."""

    name: str
    line_numbers: tuple[int, ...]
    versions: tuple[str | None, ...]


@dataclass(frozen=True)
class HashCoverage:
    """How many entries carry at least one hash.

    ``ratio`` is ``with_hashes / total``; it is ``0.0`` when there are no
    entries, so an empty lock never looks fully covered.
    """

    total: int
    with_hashes: int
    ratio: float


@dataclass(frozen=True)
class LockfileAudit:
    """Combined result of :func:`audit_lockfile`."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicatePackage, ...]
    coverage: HashCoverage

    @property
    def ok(self) -> bool:
        """True when every entry is pinned, hashed and unique."""
        return (
            not self.unpinned
            and not self.duplicates
            and self.coverage.with_hashes == self.coverage.total
        )


def canonical_name(name: str) -> str:
    """Return the PEP 503 normalised form of ``name`` (lowercase, ``-`` separators)."""
    if not isinstance(name, str):
        raise TypeError(f"package name must be str, not {type(name).__name__}")
    if not name:
        raise LockfileError("package name must not be empty")
    return _SEPARATORS_RE.sub("-", name).lower()


def _parse_hash(token: str, line_number: int) -> tuple[str, str]:
    match = _HASH_RE.fullmatch(token)
    if match is None:
        raise LockfileError(f"line {line_number}: malformed hash {token!r}")
    alg = match.group("alg")
    digest = match.group("digest")
    if alg not in HASH_LENGTHS:
        raise LockfileError(
            f"line {line_number}: unsupported hash algorithm {alg!r}; "
            f"expected one of {', '.join(HASH_LENGTHS)}"
        )
    if _HEX_RE.fullmatch(digest) is None or len(digest) != HASH_LENGTHS[alg]:
        raise LockfileError(
            f"line {line_number}: {alg} digest must be {HASH_LENGTHS[alg]} hex characters"
        )
    return alg, digest.lower()


def _parse_line(text: str, line_number: int) -> LockEntry:
    match = _LINE_RE.fullmatch(text)
    if match is None:
        raise LockfileError(f"line {line_number}: malformed requirement {text!r}")
    hashes = tuple(
        _parse_hash(token, line_number)
        for token in re.findall(r"--hash=\S+", match.group("hashes"))
    )
    return LockEntry(
        name=match.group("name"),
        operator=match.group("op"),
        version=match.group("ver"),
        hashes=hashes,
        line_number=line_number,
    )


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse lockfile ``text`` into entries in file order.

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`LockfileError` for any malformed line.
    """
    if not isinstance(text, str):
        raise TypeError(f"lockfile text must be str, not {type(text).__name__}")
    entries: list[LockEntry] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        content = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0].strip()
        if not content:
            continue
        entries.append(_parse_line(content, line_number))
    return tuple(entries)


def _validate_entries(entries: object) -> tuple[LockEntry, ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, (list, tuple)):
        raise TypeError("entries must be a list or tuple of LockEntry")
    for item in entries:
        if not isinstance(item, LockEntry):
            raise TypeError(f"expected LockEntry, not {type(item).__name__}")
    return tuple(entries)


def find_unpinned(entries: object) -> tuple[LockEntry, ...]:
    """Return entries not pinned with ``==``, in file order."""
    return tuple(e for e in _validate_entries(entries) if not e.pinned)


def find_duplicates(entries: object) -> tuple[DuplicatePackage, ...]:
    """Return packages recorded more than once, sorted by canonical name."""
    grouped: dict[str, list[LockEntry]] = {}
    for entry in _validate_entries(entries):
        grouped.setdefault(entry.canonical, []).append(entry)
    duplicates = []
    for key in sorted(grouped):
        group = grouped[key]
        if len(group) > 1:
            group.sort(key=lambda e: e.line_number)
            duplicates.append(
                DuplicatePackage(
                    name=key,
                    line_numbers=tuple(e.line_number for e in group),
                    versions=tuple(e.version for e in group),
                )
            )
    return tuple(duplicates)


def hash_coverage(entries: object) -> HashCoverage:
    """Return the share of entries that carry at least one hash."""
    checked = _validate_entries(entries)
    total = len(checked)
    with_hashes = sum(1 for e in checked if e.has_hashes)
    ratio = with_hashes / total if total else 0.0
    return HashCoverage(total=total, with_hashes=with_hashes, ratio=ratio)


def audit_lockfile(text: str) -> LockfileAudit:
    """Parse ``text`` and run every check, returning a combined result."""
    entries = parse_lockfile(text)
    return LockfileAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        coverage=hash_coverage(entries),
    )
