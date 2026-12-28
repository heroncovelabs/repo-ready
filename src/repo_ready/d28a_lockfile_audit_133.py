"""Pure, deterministic audit of ``requirements.lock``-style text.

The module parses pip-style lock lines such as::

    name==1.2.3 --hash=sha256:<64 hex chars> --hash=sha256:<64 hex chars>

and reports:

- unpinned requirements (anything other than a single ``==``/``===`` version);
- duplicate packages (compared after PEP 503 name normalization);
- hash coverage (share of requirements carrying at least one ``--hash=``).

Standard library only. No file, network, subprocess or global-state access:
every function is a pure function of its arguments.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DuplicateGroup",
    "LockEntry",
    "LockfileAuditError",
    "LockfileReport",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lock_line",
    "parse_lockfile",
]


class LockfileAuditError(ValueError):
    """Raised for malformed lock text or invalid arguments to this module."""


_NAME_RE: Final = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXTRAS_RE: Final = re.compile(r"\[\s*[A-Za-z0-9._-]+(?:\s*,\s*[A-Za-z0-9._-]+)*\s*\]")
_VERSION_RE: Final = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._+!-]*[A-Za-z0-9])?")
_REQUIREMENT_RE: Final = re.compile(
    rf"(?P<name>{_NAME_RE.pattern})\s*(?P<extras>{_EXTRAS_RE.pattern})?\s*(?P<spec>.*)"
)
_CLAUSE: Final = r"(?:===|==|!=|<=|>=|~=|<|>)\s*[A-Za-z0-9*._+!-]+"
_SPEC_RE: Final = re.compile(rf"{_CLAUSE}(?:\s*,\s*{_CLAUSE})*")
_PINNED_SPEC_RE: Final = re.compile(rf"===?\s*(?P<version>{_VERSION_RE.pattern})")
_HASH_RE: Final = re.compile(r"(?P<algo>sha256|sha384|sha512):(?P<digest>[0-9a-fA-F]+)")
_HASH_LENGTHS: Final = {"sha256": 64, "sha384": 96, "sha512": 128}
_OPTION_RE: Final = re.compile(r"(?:^|\s)(--\S*)")
_NAME_SEPARATORS_RE: Final = re.compile(r"[-_.]+")


@dataclass(frozen=True)
class LockEntry:
    """One requirement line of a lock file.

    ``version`` is the pinned version, or ``None`` when the requirement is not
    pinned with a single ``==``/``===`` specifier. ``specifier`` is the raw
    version-specifier text (empty when none was given).
    """

    name: str
    normalized_name: str
    specifier: str
    version: str | None
    hashes: tuple[str, ...]
    line_number: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def has_hashes(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicateGroup:
    """Two or more entries sharing one normalized package name."""

    normalized_name: str
    entries: tuple[LockEntry, ...]


@dataclass(frozen=True)
class LockfileReport:
    """Result of :func:`audit_lockfile`. All tuples are deterministically ordered."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    hashed_count: int
    hash_coverage: float


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise LockfileAuditError(f"invalid package name: {name!r}")
    return _NAME_SEPARATORS_RE.sub("-", name).lower()


def _strip_comment(line: str) -> str:
    match = re.search(r"(?:^|\s)#", line)
    return line[: match.start()] if match else line


def parse_lock_line(line: str, line_number: int = 1) -> LockEntry | None:
    """Parse one logical lock line.

    Returns ``None`` for blank lines and comment-only lines. Raises
    :class:`LockfileAuditError` for malformed requirements, unsupported options
    and invalid hashes. Error messages name the line number, never the raw line.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not isinstance(line_number, int) or isinstance(line_number, bool) or line_number < 1:
        raise LockfileAuditError(f"line_number must be a positive int, got {line_number!r}")

    content = _strip_comment(line).strip()
    if not content:
        return None
    if content.startswith("-"):
        raise LockfileAuditError(f"line {line_number}: options are not supported here")

    hashes: list[str] = []
    requirement_part = content
    option_match = _OPTION_RE.search(content)
    if option_match:
        requirement_part = content[: option_match.start()].strip()
        for option in _OPTION_RE.findall(content):
            if not option.startswith("--hash="):
                raise LockfileAuditError(
                    f"line {line_number}: unsupported option {option.split('=')[0]!r}"
                )
        for token in content[option_match.start():].split():
            if not token.startswith("--hash="):
                raise LockfileAuditError(f"line {line_number}: unexpected token {token.split('=')[0]!r}")
            value = token[len("--hash="):]
            hash_match = _HASH_RE.fullmatch(value)
            if not hash_match:
                raise LockfileAuditError(f"line {line_number}: malformed hash option")
            algo = hash_match.group("algo")
            if len(hash_match.group("digest")) != _HASH_LENGTHS[algo]:
                raise LockfileAuditError(f"line {line_number}: {algo} digest has wrong length")
            hashes.append(value)

    marker_free = requirement_part.split(";", 1)[0].strip()
    if not marker_free:
        raise LockfileAuditError(f"line {line_number}: missing requirement")
    req = _REQUIREMENT_RE.fullmatch(marker_free)
    if not req:
        raise LockfileAuditError(f"line {line_number}: malformed requirement")

    name = req.group("name")
    specifier = req.group("spec").strip()
    version: str | None = None
    if specifier:
        if not _SPEC_RE.fullmatch(specifier):
            raise LockfileAuditError(f"line {line_number}: malformed version specifier")
        pinned = _PINNED_SPEC_RE.fullmatch(specifier)
        if pinned and "*" not in pinned.group("version"):
            version = pinned.group("version")

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        specifier=specifier,
        version=version,
        hashes=tuple(hashes),
        line_number=line_number,
    )


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    """Yield ``(first_line_number, logical_line)`` joining backslash continuations."""
    pending: list[str] = []
    start = 1
    for number, raw in enumerate(text.splitlines(), start=1):
        if not pending:
            start = number
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(raw)
        yield start, " ".join(part.strip() for part in pending)
        pending = []
    if pending:
        yield start, " ".join(part.strip() for part in pending)


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse full lock-file text into entries, in file order.

    Blank and comment lines are skipped. An empty or comment-only text yields
    an empty tuple. Backslash line continuations are joined.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[LockEntry] = []
    for number, logical in _logical_lines(text):
        entry = parse_lock_line(logical, number)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def _validate_entries(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    result = tuple(entries)
    for item in result:
        if not isinstance(item, LockEntry):
            raise TypeError(f"entries must contain LockEntry, not {type(item).__name__}")
    return result


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Entries not pinned to one exact version, sorted by (normalized name, line)."""
    unpinned = [e for e in _validate_entries(entries) if not e.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line_number)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Groups of entries sharing a normalized name, sorted by name.

    Entries inside a group keep file order. Groups are reported even when the
    versions differ, since a lock file should name each package once.
    """
    groups: dict[str, list[LockEntry]] = {}
    for entry in _validate_entries(entries):
        groups.setdefault(entry.normalized_name, []).append(entry)
    return tuple(
        DuplicateGroup(normalized_name=name, entries=tuple(items))
        for name, items in sorted(groups.items())
        if len(items) > 1
    )


def hash_coverage(entries: Iterable[LockEntry]) -> float:
    """Fraction of entries with at least one hash, in ``[0.0, 1.0]``.

    An empty collection returns ``0.0`` so an empty lock never reports full coverage.
    """
    items = _validate_entries(entries)
    if not items:
        return 0.0
    hashed = sum(1 for e in items if e.has_hashes)
    return hashed / len(items)


def audit_lockfile(text: str) -> LockfileReport:
    """Parse ``text`` and compute unpinned, duplicate and hash-coverage results."""
    entries = parse_lockfile(text)
    hashed = sum(1 for e in entries if e.has_hashes)
    return LockfileReport(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        hashed_count=hashed,
        hash_coverage=hash_coverage(entries),
    )
