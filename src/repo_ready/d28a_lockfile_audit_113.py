"""Pure, deterministic audit of ``requirements.lock`` text (variant d28a-113).

``audit_lockfile_text`` parses the text of a hash-pinned requirements lock and
reports:

- ``unpinned``: entries whose version is not fixed with ``==`` or ``===``
  (ranges, bare names and direct URL references);
- ``duplicates``: normalized package names that appear on more than one entry,
  with the 1-based line numbers of every occurrence;
- ``hash_coverage``: the fraction of entries that carry at least one valid
  ``--hash=<algo>:<hex>`` option (``0.0`` when there are no entries).

Parsing rules: ``#`` comments and blank lines are skipped; a trailing backslash
continues a record onto the next physical line; an environment marker after
``;`` is ignored. Malformed records raise :class:`LockfileParseError` naming the
line number, never echoing the raw text, which may carry index credentials.

The module uses only the standard library and has no side effects: it never
reads files, touches the network or spawns processes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "HASH_ALGORITHMS",
    "LockEntry",
    "LockfileAudit",
    "LockfileParseError",
    "DuplicatePackage",
    "audit_lockfile_text",
    "normalize_name",
    "parse_lock_text",
    "parse_lock_line",
]

HASH_ALGORITHMS: dict[str, int] = {"sha256": 64, "sha384": 96, "sha512": 128}

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_EXTRAS_RE = re.compile(r"\[[A-Za-z0-9._,\s-]*\]")
_PIN_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*")
_HEX_RE = re.compile(r"[0-9a-fA-F]+")
_UNPINNED_LEADERS = ("<", ">", "=", "!", "~", "@")
_MAX_LINE_LENGTH = 4096


class LockfileParseError(ValueError):
    """Raised for malformed lock records; the message names the line number."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement record. ``version`` is ``None`` when it is not pinned."""

    name: str
    normalized_name: str
    version: str | None
    hashes: tuple[str, ...]
    line_number: int

    @property
    def pinned(self) -> bool:
        return self.version is not None

    @property
    def hashed(self) -> bool:
        return len(self.hashes) > 0


@dataclass(frozen=True)
class DuplicatePackage:
    """A normalized package name recorded more than once, with its line numbers."""

    normalized_name: str
    line_numbers: tuple[int, ...]


@dataclass(frozen=True)
class LockfileAudit:
    """Result of auditing a lock text. All tuples are sorted deterministically."""

    entries: tuple[LockEntry, ...]
    unpinned: tuple[LockEntry, ...]
    duplicates: tuple[DuplicatePackage, ...]
    hash_coverage: float


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid package name: {name!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def _check_hash(token: str, line_number: int) -> str:
    body = token[len("--hash="):]
    algo, sep, digest = body.partition(":")
    if not sep or algo not in HASH_ALGORITHMS:
        raise LockfileParseError(
            f"line {line_number}: hash must be sha256, sha384 or sha512 with ':' separator"
        )
    if len(digest) != HASH_ALGORITHMS[algo] or not _HEX_RE.fullmatch(digest):
        raise LockfileParseError(
            f"line {line_number}: {algo} digest must be {HASH_ALGORITHMS[algo]} hex characters"
        )
    return f"{algo}:{digest.lower()}"


def _parse_record(text: str, line_number: int) -> LockEntry | None:
    if "\x00" in text or any(ord(c) < 32 and c != "\t" for c in text):
        raise LockfileParseError(f"line {line_number}: control characters are not allowed")
    body = re.sub(r"(?:^|\s)#.*$", "", text).strip()
    if not body:
        return None
    body = body.split(";", 1)[0].strip()  # drop environment markers
    if not body:
        raise LockfileParseError(f"line {line_number}: empty requirement before marker")
    if body.startswith("-"):
        raise LockfileParseError(f"line {line_number}: pip option lines are not supported")

    tokens = body.split()
    spec_token, option_tokens = tokens[0], tokens[1:]

    name_match = _NAME_RE.match(spec_token)
    if name_match is None:
        raise LockfileParseError(f"line {line_number}: missing or invalid package name")
    name = name_match.group(0)
    rest = spec_token[name_match.end():]
    if rest.startswith("["):
        extras = _EXTRAS_RE.match(rest)
        if extras is None:
            raise LockfileParseError(f"line {line_number}: malformed extras")
        rest = rest[extras.end():]

    version: str | None = None
    if rest.startswith("===") or rest.startswith("=="):
        op_len = 3 if rest.startswith("===") else 2
        candidate = rest[op_len:]
        if candidate == "":
            raise LockfileParseError(f"line {line_number}: '==' without a version")
        if _PIN_VERSION_RE.fullmatch(candidate):
            version = candidate
        # Otherwise it is a range such as "==1.0,<2": not an exact pin.
    elif rest == "" or rest.startswith(_UNPINNED_LEADERS):
        version = None
    else:
        raise LockfileParseError(f"line {line_number}: invalid version specifier")

    is_url_reference = rest.startswith("@") or (
        bool(option_tokens) and option_tokens[0].startswith("@")
    )
    hashes: list[str] = []
    for token in option_tokens:
        if not token.startswith("--hash="):
            if is_url_reference:
                continue  # part of a "name @ url" reference, which is unpinned
            raise LockfileParseError(f"line {line_number}: unsupported option token")
        digest = _check_hash(token, line_number)
        if digest not in hashes:
            hashes.append(digest)

    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        hashes=tuple(hashes),
        line_number=line_number,
    )


def parse_lock_line(line: str, line_number: int = 1) -> LockEntry | None:
    """Parse one physical lock line. Returns ``None`` for blank or comment-only lines.

    Raises :class:`LockfileParseError` for malformed records and ``TypeError``
    for non-string input. Trailing backslash continuations are only handled by
    :func:`parse_lock_text`.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 1:
        raise ValueError("line_number must be a positive int")
    if len(line) > _MAX_LINE_LENGTH:
        raise LockfileParseError(f"line {line_number}: exceeds {_MAX_LINE_LENGTH} characters")
    return _parse_record(line, line_number)


def parse_lock_text(text: str) -> tuple[LockEntry, ...]:
    """Parse a whole lock text into entries ordered by line number.

    Continuation lines (ending in ``\\``) are joined into one record that is
    attributed to the line where the record starts.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[LockEntry] = []
    pending: list[str] = []
    start_line = 0
    lines = text.splitlines()
    for index, raw in enumerate(lines, start=1):
        if len(raw) > _MAX_LINE_LENGTH:
            raise LockfileParseError(f"line {index}: exceeds {_MAX_LINE_LENGTH} characters")
        if not pending:
            start_line = index
        stripped = raw.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(raw)
        entry = _parse_record(" ".join(pending), start_line)
        pending = []
        if entry is not None:
            entries.append(entry)
    if pending:
        entry = _parse_record(" ".join(pending), start_line)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def audit_lockfile_text(text: str) -> LockfileAudit:
    """Audit lock text for unpinned entries, duplicates and hash coverage."""
    entries = parse_lock_text(text)
    unpinned = tuple(e for e in entries if not e.pinned)
    hashed_count = sum(1 for e in entries if e.hashed)
    coverage = hashed_count / len(entries) if entries else 0.0

    occurrences: dict[str, list[int]] = {}
    for entry in entries:
        occurrences.setdefault(entry.normalized_name, []).append(entry.line_number)
    duplicates = tuple(
        DuplicatePackage(normalized_name=key, line_numbers=tuple(lines))
        for key, lines in sorted(occurrences.items())
        if len(lines) > 1
    )
    return LockfileAudit(
        entries=entries,
        unpinned=unpinned,
        duplicates=duplicates,
        hash_coverage=coverage,
    )
