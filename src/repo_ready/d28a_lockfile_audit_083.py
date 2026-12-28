"""Pure, deterministic audit of ``requirements.lock``-style lines (variant d28a-083).

Each requirement line has the form::

    name==version [--hash=sha256:<hex> ...]

Blank lines and lines whose first non-space character is ``#`` are ignored.
The module performs no I/O: callers pass text or an iterable of lines.

Public API:

- ``parse_lockfile_lines(lines)`` -> tuple of ``LockEntry`` in file order;
- ``find_unpinned(entries)`` -> entries not pinned with ``==``/``===``;
- ``find_duplicates(entries)`` -> ``DuplicateGroup`` per repeated normalized name;
- ``hash_coverage(entries)`` -> ``HashCoverage`` (entries carrying at least one hash);
- ``audit_lockfile(lines)`` -> ``LockfileAudit`` combining all of the above.

Malformed records raise ``LockfileParseError`` (a ``ValueError``) naming the
1-based line number. Wrongly typed inputs raise ``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DuplicateGroup",
    "HashCoverage",
    "LockEntry",
    "LockfileAudit",
    "LockfileParseError",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lockfile_lines",
]

_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_SPEC_RE = re.compile(r"^(===|==|~=|!=|<=|>=|<|>)(\S+)$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+!-]*$")
_HASH_RE = re.compile(r"^--hash=(sha256|sha384|sha512):([0-9a-fA-F]+)$")
_HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
_PIN_OPERATORS = frozenset({"==", "==="})


class LockfileParseError(ValueError):
    """Raised for a malformed lock line; the message includes its line number."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement line.

    ``operator`` and ``version`` are ``None`` for a bare name with no version
    specifier. ``hashes`` keeps the order the hashes appear on the line.
    ``line_number`` is 1-based.
    """

    name: str
    normalized_name: str
    operator: str | None
    version: str | None
    hashes: tuple[str, ...]
    line_number: int

    @property
    def is_pinned(self) -> bool:
        return self.operator in _PIN_OPERATORS and self.version is not None


@dataclass(frozen=True)
class DuplicateGroup:
    """A normalized package name that appears on more than one line."""

    normalized_name: str
    line_numbers: tuple[int, ...]


@dataclass(frozen=True)
class HashCoverage:
    """Count of entries that carry at least one hash.

    ``ratio`` is ``with_hashes / total``, or ``0.0`` when there are no entries.
    """

    total: int
    with_hashes: int

    @property
    def ratio(self) -> float:
        if self.total == 0:
            return 0.0
        return self.with_hashes / self.total


@dataclass(frozen=True)
class LockfileAudit:
    """Combined result of ``audit_lockfile``. All tuples are deterministically ordered."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    coverage: HashCoverage


def normalize_name(name: str) -> str:
    """Normalize a distribution name per PEP 503 (lowercase, runs of ``-_.`` -> ``-``)."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    return re.sub(r"[-_.]+", "-", name).lower()


def _fail(line_number: int, reason: str) -> LockfileParseError:
    return LockfileParseError(f"line {line_number}: {reason}")


def _parse_line(text: str, line_number: int) -> LockEntry:
    tokens = text.split()
    spec_token, hash_tokens = tokens[0], tokens[1:]

    operator: str | None = None
    version: str | None = None
    name = spec_token
    for op in ("===", "==", "~=", "!=", "<=", ">=", "<", ">"):
        idx = spec_token.find(op)
        if idx != -1:
            name = spec_token[:idx]
            match = _SPEC_RE.match(spec_token[idx:])
            if match is None:
                raise _fail(line_number, f"invalid version specifier in {spec_token!r}")
            operator, version = match.group(1), match.group(2)
            if operator in _PIN_OPERATORS and not _VERSION_RE.match(version):
                raise _fail(line_number, f"invalid version {version!r}")
            break

    if not _NAME_RE.match(name):
        raise _fail(line_number, f"invalid package name {name!r}")

    hashes: list[str] = []
    for token in hash_tokens:
        match = _HASH_RE.match(token)
        if match is None:
            raise _fail(line_number, f"invalid hash option {token!r}")
        algo, digest = match.group(1), match.group(2)
        if len(digest) != _HASH_LENGTHS[algo]:
            raise _fail(line_number, f"{algo} digest has wrong length {len(digest)}")
        hashes.append(f"{algo}:{digest.lower()}")

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        operator=operator,
        version=version,
        hashes=tuple(hashes),
        line_number=line_number,
    )


def parse_lockfile_lines(lines: str | Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse lock lines into ``LockEntry`` values in file order.

    A ``str`` is split on line boundaries. Each element of an iterable must be a
    ``str``. Blank and ``#`` comment lines are skipped but still counted in line
    numbers. Raises ``LockfileParseError`` for malformed records.
    """
    if isinstance(lines, (bytes, bytearray)):
        raise TypeError("lines must be str or an iterable of str, not bytes")
    if isinstance(lines, str):
        source: Iterable[str] = lines.splitlines()
    else:
        try:
            source = iter(lines)
        except TypeError as exc:
            raise TypeError("lines must be str or an iterable of str") from exc

    entries: list[LockEntry] = []
    for line_number, raw in enumerate(source, start=1):
        if not isinstance(raw, str):
            raise TypeError(
                f"line {line_number}: expected str, not {type(raw).__name__}"
            )
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        entries.append(_parse_line(text, line_number))
    return tuple(entries)


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries not pinned to one exact version, sorted by (normalized name, line)."""
    unpinned = [e for e in _checked(entries) if not e.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line_number)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return one group per normalized name seen more than once, sorted by name."""
    by_name: dict[str, list[int]] = {}
    for entry in _checked(entries):
        by_name.setdefault(entry.normalized_name, []).append(entry.line_number)
    return tuple(
        DuplicateGroup(normalized_name=name, line_numbers=tuple(sorted(lines)))
        for name, lines in sorted(by_name.items())
        if len(lines) > 1
    )


def hash_coverage(entries: Iterable[LockEntry]) -> HashCoverage:
    """Count entries that carry at least one ``--hash=`` option."""
    checked = _checked(entries)
    return HashCoverage(
        total=len(checked),
        with_hashes=sum(1 for e in checked if e.hashes),
    )


def audit_lockfile(lines: str | Iterable[str]) -> LockfileAudit:
    """Parse ``lines`` and compute unpinned entries, duplicates and hash coverage."""
    entries = parse_lockfile_lines(lines)
    return LockfileAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        coverage=hash_coverage(entries),
    )


def _checked(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    if isinstance(entries, (str, bytes)):
        raise TypeError("entries must be an iterable of LockEntry, not a string")
    result = tuple(entries)
    for item in result:
        if not isinstance(item, LockEntry):
            raise TypeError(f"expected LockEntry, not {type(item).__name__}")
    return result
