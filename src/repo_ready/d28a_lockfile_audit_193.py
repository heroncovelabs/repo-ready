"""Deterministic, offline audit of ``requirements.lock`` text (variant d28a-193).

Pure standard-library helpers that operate on lock-file *text* supplied by the
caller. Nothing touches the filesystem, the network or subprocesses, and no
global state is mutated.

Public API:

- :func:`parse_requirement_line` parses one line into a :class:`LockEntry`
  (or ``None`` for blank, comment-only and pip option lines).
- :func:`parse_lockfile` parses a whole document into entries in file order.
- :func:`find_unpinned` returns entries that are not pinned with ``==``/``===``
  to one exact version, sorted by ``(normalized_name, line)``.
- :func:`find_duplicates` returns groups of entries sharing a normalized name,
  sorted by normalized name, each group ordered by line.
- :func:`hash_coverage` reports how many entries carry at least one hash.
- :func:`audit_lockfile` combines all of the above into a :class:`LockAudit`.

Malformed records raise :class:`LockfileError` (a ``ValueError``) that names the
1-based line number and the reason. Error messages never echo the raw line,
because lock lines may carry credentials inside index URLs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "HashCoverage",
    "LockAudit",
    "LockEntry",
    "LockfileError",
    "DuplicateGroup",
    "audit_lockfile",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lockfile",
    "parse_requirement_line",
]

_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_HASH_OPTION_RE = re.compile(r"--hash(?:=|\s+)(\S+)")
_HASH_VALUE_RE = re.compile(r"([A-Za-z0-9_-]+):([0-9a-fA-F]+)")
_REQUIREMENT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[[^\]]*\])?\s*(?P<spec>.*)"
)
_EXACT_SPEC_RE = re.compile(r"===?\s*(?P<version>[A-Za-z0-9][A-Za-z0-9._+!-]*)")
_OPERATOR_ONLY_RE = re.compile(r"===?\s*")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_SPEC_START_CHARS = "<>=!~"

# Expected hex digest lengths for the algorithms pip itself accepts.
_KNOWN_DIGEST_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}


class LockfileError(ValueError):
    """Raised for malformed lock-file input. Carries the 1-based line number."""

    def __init__(self, line: int, reason: str) -> None:
        self.line = line
        self.reason = reason
        super().__init__(f"line {line}: {reason}")


@dataclass(frozen=True)
class LockEntry:
    """One requirement from a lock file.

    ``version`` is the exact pinned version, or ``None`` when the requirement
    is not pinned with ``==``/``===``. ``hashes`` are the ``alg:hex`` values in
    file order. ``line`` is 1-based.
    """

    name: str
    normalized_name: str
    version: str | None
    hashes: tuple[str, ...]
    line: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def has_hash(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicateGroup:
    """Two or more entries that share one normalized package name."""

    normalized_name: str
    entries: tuple[LockEntry, ...]


@dataclass(frozen=True)
class HashCoverage:
    """Count of entries carrying at least one hash.

    ``ratio`` is ``covered / total`` and ``0.0`` when there are no entries.
    """

    covered: int
    total: int
    ratio: float


@dataclass(frozen=True)
class LockAudit:
    """Combined result of :func:`audit_lockfile`."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    coverage: HashCoverage


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError("name must be str")
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


def _check_line_no(line_no: int) -> None:
    if isinstance(line_no, bool) or not isinstance(line_no, int):
        raise TypeError("line_no must be int")
    if line_no < 1:
        raise ValueError("line_no must be >= 1")


def parse_requirement_line(line: str, line_no: int = 1) -> LockEntry | None:
    """Parse one lock-file line.

    Returns ``None`` for blank lines, comment-only lines and pip option lines
    (those starting with ``-``). Raises :class:`LockfileError` for malformed
    requirements.
    """
    if not isinstance(line, str):
        raise TypeError("line must be str")
    _check_line_no(line_no)

    text = _COMMENT_RE.sub("", line).strip()
    if not text or text.startswith("-"):
        return None

    hashes: list[str] = []
    for match in _HASH_OPTION_RE.finditer(text):
        value = match.group(1)
        hash_match = _HASH_VALUE_RE.fullmatch(value)
        if hash_match is None:
            raise LockfileError(line_no, "malformed --hash value; expected alg:hex")
        algorithm = hash_match.group(1).lower()
        digest = hash_match.group(2)
        expected = _KNOWN_DIGEST_LENGTHS.get(algorithm)
        if expected is not None and len(digest) != expected:
            raise LockfileError(
                line_no,
                f"{algorithm} digest must be {expected} hex characters",
            )
        hashes.append(value)
    remainder = _HASH_OPTION_RE.sub(" ", text)
    if "--hash" in remainder:
        raise LockfileError(line_no, "--hash option without a value")

    if ";" in remainder:
        remainder, marker = remainder.split(";", 1)
        if not marker.strip():
            raise LockfileError(line_no, "empty environment marker")
    remainder = remainder.strip()

    if " --" in f" {remainder}" or remainder.startswith("--"):
        raise LockfileError(line_no, "unsupported option in requirement")

    match = _REQUIREMENT_RE.fullmatch(remainder)
    if match is None:
        raise LockfileError(line_no, "missing or invalid package name")
    name = match.group("name")
    spec = match.group("spec").strip()

    version: str | None
    if not spec:
        version = None
    elif _OPERATOR_ONLY_RE.fullmatch(spec):
        raise LockfileError(line_no, "version operator without a version")
    else:
        exact = _EXACT_SPEC_RE.fullmatch(spec)
        if exact is not None:
            version = exact.group("version")
        elif spec[0] in _SPEC_START_CHARS:
            version = None
        else:
            raise LockfileError(line_no, "invalid version specifier")

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        hashes=tuple(hashes),
        line=line_no,
    )


def parse_lockfile(text: str) -> tuple[LockEntry, ...]:
    """Parse a whole lock-file document into entries in file order.

    Blank lines, comments and pip option lines are skipped. A trailing
    backslash joins the next physical line, which is how pip wraps long
    ``--hash`` lists. The reported line number is the first physical line of
    the joined record.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")

    entries: list[LockEntry] = []
    pending: list[str] = []
    pending_start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not pending:
            pending_start = number
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(raw)
        entry = parse_requirement_line(" ".join(pending), pending_start)
        pending = []
        if entry is not None:
            entries.append(entry)
    if pending:
        entry = parse_requirement_line(" ".join(pending), pending_start)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def _check_entries(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    checked = tuple(entries)
    for item in checked:
        if not isinstance(item, LockEntry):
            raise TypeError("entries must contain only LockEntry values")
    return checked


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries without an exact ``==``/``===`` pin, sorted deterministically."""
    unpinned = [entry for entry in _check_entries(entries) if not entry.is_pinned]
    return tuple(sorted(unpinned, key=lambda e: (e.normalized_name, e.line)))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return groups of entries sharing a normalized name (only groups of size >= 2)."""
    buckets: dict[str, list[LockEntry]] = {}
    for entry in _check_entries(entries):
        buckets.setdefault(entry.normalized_name, []).append(entry)
    groups = [
        DuplicateGroup(
            normalized_name=name,
            entries=tuple(sorted(group, key=lambda e: e.line)),
        )
        for name, group in buckets.items()
        if len(group) > 1
    ]
    return tuple(sorted(groups, key=lambda g: g.normalized_name))


def hash_coverage(entries: Iterable[LockEntry]) -> HashCoverage:
    """Return how many entries carry at least one hash."""
    checked = _check_entries(entries)
    covered = sum(1 for entry in checked if entry.has_hash)
    total = len(checked)
    ratio = covered / total if total else 0.0
    return HashCoverage(covered=covered, total=total, ratio=ratio)


def audit_lockfile(text: str) -> LockAudit:
    """Parse ``text`` and compute unpinned entries, duplicates and hash coverage."""
    entries = parse_lockfile(text)
    return LockAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        coverage=hash_coverage(entries),
    )
