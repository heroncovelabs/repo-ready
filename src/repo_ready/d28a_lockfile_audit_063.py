"""Pure, deterministic audit of ``requirements.lock``-style text (variant d28a-063).

Public API:

- ``parse_lock_text(text)`` -> ``tuple[LockEntry, ...]``: parses requirement lines,
  joins ``\\`` continuations, strips comments and collects ``--hash=`` options.
- ``find_unpinned(entries)`` -> entries not pinned to one exact ``==``/``===`` version.
- ``find_duplicates(entries)`` -> ``DuplicateGroup`` per PEP 503 normalized name that
  appears more than once.
- ``hash_coverage(entries)`` -> ``HashCoverage`` (hashed / total; ``0.0`` when empty).
- ``audit_lock_text(text)`` -> ``LockAudit`` combining all of the above.

Malformed input raises ``LockfileFormatError`` with the 1-based line number. Error
messages never echo raw lines or URLs, because those may carry credentials. The
module uses only the standard library and performs no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "DuplicateGroup",
    "HashCoverage",
    "LockAudit",
    "LockEntry",
    "LockfileFormatError",
    "audit_lock_text",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lock_text",
]


class LockfileFormatError(ValueError):
    """Raised when lock text is not a str or contains a malformed record."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement from a lock file.

    ``version`` is set only for a single exact ``==``/``===`` pin without wildcards.
    ``specifier`` is the raw version clause (empty when no version constraint exists).
    ``hashes`` holds the ``algorithm:digest`` strings in file order.
    """

    name: str
    line: int
    version: str | None
    specifier: str
    hashes: tuple[str, ...]

    @property
    def normalized_name(self) -> str:
        return normalize_name(self.name)

    @property
    def is_pinned(self) -> bool:
        return self.version is not None


@dataclass(frozen=True)
class DuplicateGroup:
    """A normalized package name that appears on several lines."""

    name: str
    lines: tuple[int, ...]


@dataclass(frozen=True)
class HashCoverage:
    """Count of entries that carry at least one ``--hash=`` option."""

    total: int
    hashed: int
    ratio: float


@dataclass(frozen=True)
class LockAudit:
    """Combined result of ``audit_lock_text``; all tuples are deterministically ordered."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicateGroup, ...]
    coverage: HashCoverage


_NAME_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?P<extras>\[[A-Za-z0-9._,\s-]*\])?\s*(?P<rest>.*)$"
)
_CLAUSE_RE = re.compile(r"^(?P<op>===|==|~=|!=|<=|>=|<|>)\s*(?P<version>\S+)$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+!-]*$")
_HASH_RE = re.compile(r"^--hash=(?P<digest>[A-Za-z0-9_-]+:[0-9A-Fa-f]+)$")
_SEPARATOR_RE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    if not isinstance(name, str):
        raise LockfileFormatError("package name must be a str")
    if not name.strip():
        raise LockfileFormatError("package name must not be empty")
    return _SEPARATOR_RE.sub("-", name.strip()).lower()


def _strip_comment(line: str) -> str:
    # A '#' starts a comment only at line start or after whitespace (pip rule).
    match = re.search(r"(^|\s)#", line)
    if match:
        return line[: match.start()]
    return line


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    pending: list[str] = []
    start = 0
    for number, physical in enumerate(text.splitlines(), start=1):
        if not pending:
            start = number
        stripped = physical.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(physical)
        yield start, " ".join(part.strip() for part in pending)
        pending = []
    if pending:
        yield start, " ".join(part.strip() for part in pending)


def _parse_record(line_no: int, logical: str) -> LockEntry:
    content = _strip_comment(logical).strip()
    tokens = content.split()
    requirement_tokens: list[str] = []
    option_tokens: list[str] = []
    seen_option = False
    for token in tokens:
        if token.startswith("-"):
            if not requirement_tokens:
                raise LockfileFormatError(
                    f"line {line_no}: option lines are not supported in a lock file"
                )
            seen_option = True
            option_tokens.append(token)
        elif seen_option:
            option_tokens.append(token)
        else:
            requirement_tokens.append(token)

    requirement = " ".join(requirement_tokens)
    match = _NAME_RE.match(requirement)
    if match is None:
        raise LockfileFormatError(f"line {line_no}: missing or invalid package name")
    name = match.group("name")
    rest = match.group("rest").split(";", 1)[0].strip()

    version: str | None = None
    specifier = ""
    if rest.startswith("@"):
        # Direct URL reference: keep only the marker, never the URL (may hold credentials).
        specifier = "@"
    elif rest and rest[0] not in "<>=!~":
        raise LockfileFormatError(f"line {line_no}: missing or invalid package name")
    elif rest:
        specifier = rest
        clause = _CLAUSE_RE.match(rest)
        if clause and clause.group("op") in ("==", "==="):
            candidate = clause.group("version")
            if _VERSION_RE.match(candidate) and "*" not in candidate:
                version = candidate

    hashes: list[str] = []
    for token in option_tokens:
        hash_match = _HASH_RE.match(token)
        if hash_match is None:
            if token.startswith("--hash="):
                raise LockfileFormatError(f"line {line_no}: malformed --hash option")
            raise LockfileFormatError(f"line {line_no}: unsupported option in lock record")
        hashes.append(hash_match.group("digest"))

    return LockEntry(
        name=name,
        line=line_no,
        version=version,
        specifier=specifier,
        hashes=tuple(hashes),
    )


def parse_lock_text(text: str) -> tuple[LockEntry, ...]:
    """Parse lock text into entries in file order. Blank and comment lines are skipped."""
    if not isinstance(text, str):
        raise LockfileFormatError("lock text must be a str")
    entries: list[LockEntry] = []
    for line_no, logical in _logical_lines(text):
        content = _strip_comment(logical).strip()
        if not content:
            continue
        entries.append(_parse_record(line_no, logical))
    return tuple(entries)


def _require_entries(entries: object) -> tuple[LockEntry, ...]:
    if not isinstance(entries, (tuple, list)):
        raise LockfileFormatError("entries must be a tuple or list of LockEntry")
    for item in entries:
        if not isinstance(item, LockEntry):
            raise LockfileFormatError("entries must contain only LockEntry values")
    return tuple(entries)


def find_unpinned(entries: Sequence[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries without a single exact version pin, in (line) file order."""
    checked = _require_entries(entries)
    return tuple(sorted((e for e in checked if not e.is_pinned), key=lambda e: e.line))


def find_duplicates(entries: Sequence[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return groups of entries sharing a normalized name, sorted by name."""
    checked = _require_entries(entries)
    buckets: dict[str, list[int]] = {}
    for entry in checked:
        buckets.setdefault(entry.normalized_name, []).append(entry.line)
    groups = [
        DuplicateGroup(name=name, lines=tuple(sorted(lines)))
        for name, lines in buckets.items()
        if len(lines) > 1
    ]
    return tuple(sorted(groups, key=lambda g: g.name))


def hash_coverage(entries: Sequence[LockEntry]) -> HashCoverage:
    """Return hashed/total ratio. An empty input yields total=0 and ratio=0.0."""
    checked = _require_entries(entries)
    total = len(checked)
    hashed = sum(1 for e in checked if e.hashes)
    ratio = hashed / total if total else 0.0
    return HashCoverage(total=total, hashed=hashed, ratio=ratio)


def audit_lock_text(text: str) -> LockAudit:
    """Parse ``text`` and compute unpinned, duplicate and hash-coverage results."""
    entries = parse_lock_text(text)
    return LockAudit(
        entries=entries,
        unpinned=find_unpinned(entries),
        duplicates=find_duplicates(entries),
        coverage=hash_coverage(entries),
    )
