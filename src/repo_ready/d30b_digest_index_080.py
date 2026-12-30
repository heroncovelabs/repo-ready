"""Canonical SHA-256 file indexes: build, serialize, parse and diff (variant d30b-080).

An index is a tuple of :class:`IndexEntry` values sorted by path, one per
file, each holding the file's POSIX relative path, the lowercase hex SHA-256
of its bytes and its git-style mode (``100644`` regular, ``100755``
executable, ``120000`` symlink).  :func:`build_index` hashes in-memory file
records, skipping paths that match ignore globs; :func:`format_index` and
:func:`parse_index` convert to and from the canonical text form, one
``<digest> <mode> <path>`` line per entry, each ending in ``\\n``.

:func:`diff_indexes` compares two indexes.  A removed path and an added path
with the same digest and mode are paired as a rename; when several candidates
share a digest and mode they are paired in sorted path order, so the result
is deterministic.

Ignore globs use :func:`fnmatch.fnmatchcase`.  A pattern without ``/`` is
matched against every path segment (``*.pyc`` or ``build`` anywhere); a
pattern with ``/`` is matched against the whole path, where ``*`` may cross
``/``.  All malformed input raises :class:`DigestIndexError`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

MODE_REGULAR = 0o100644
MODE_EXECUTABLE = 0o100755
MODE_SYMLINK = 0o120000
ALLOWED_MODES = frozenset({MODE_REGULAR, MODE_EXECUTABLE, MODE_SYMLINK})

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_LINE_RE = re.compile(r"(?P<digest>[0-9a-f]{64}) (?P<mode>[0-7]{6}) (?P<path>[^\n]+)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")


class DigestIndexError(ValueError):
    """Raised for malformed paths, records, patterns or index text."""


def validate_path(path: object) -> str:
    """Return ``path`` if it is a clean relative POSIX path, else raise."""
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise DigestIndexError("path must not be empty")
    if _CONTROL_RE.search(path):
        raise DigestIndexError(f"path contains control characters: {path!r}")
    if path != path.strip():
        raise DigestIndexError(f"path has leading or trailing whitespace: {path!r}")
    if "\\" in path:
        raise DigestIndexError(f"path must use '/' separators: {path!r}")
    if path.startswith("/"):
        raise DigestIndexError(f"path must be relative: {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise DigestIndexError(f"path has an empty, '.' or '..' segment: {path!r}")
    return path


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise DigestIndexError(f"mode must be an int, got {type(mode).__name__}")
    if mode not in ALLOWED_MODES:
        raise DigestIndexError(f"unsupported mode {mode:o}; allowed: 100644, 100755, 120000")
    return mode


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One indexed file; fields are validated at construction time."""

    path: str
    digest: str
    mode: int = MODE_REGULAR

    def __post_init__(self) -> None:
        validate_path(self.path)
        if not isinstance(self.digest, str) or not _DIGEST_RE.fullmatch(self.digest):
            raise DigestIndexError(f"digest must be 64 lowercase hex characters: {self.digest!r}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class Change:
    """A path present in both indexes whose digest or mode differs."""

    old: IndexEntry
    new: IndexEntry

    @property
    def path(self) -> str:
        return self.new.path


@dataclass(frozen=True)
class Rename:
    """A removed path paired with an added path of equal digest and mode."""

    old_path: str
    new_path: str
    digest: str
    mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[IndexEntry, ...] = ()
    removed: tuple[IndexEntry, ...] = ()
    modified: tuple[Change, ...] = ()
    mode_changed: tuple[Change, ...] = ()
    renamed: tuple[Rename, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def validate_patterns(patterns: Iterable[str]) -> tuple[str, ...]:
    """Return ignore globs as a tuple, rejecting empty or multi-line patterns."""
    if isinstance(patterns, str):
        raise DigestIndexError("patterns must be an iterable of strings, not a string")
    result = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise DigestIndexError(f"pattern must be a string, got {type(pattern).__name__}")
        if not pattern.strip():
            raise DigestIndexError("pattern must not be empty")
        if _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"pattern contains control characters: {pattern!r}")
        result.append(pattern)
    return tuple(result)


def is_ignored(path: str, patterns: Iterable[str]) -> bool:
    """Return True if ``path`` matches any ignore glob."""
    segments = validate_path(path).split("/")
    for pattern in validate_patterns(patterns):
        if "/" in pattern:
            if fnmatchcase(path, pattern):
                return True
        elif any(fnmatchcase(segment, pattern) for segment in segments):
            return True
    return False


def build_index(
    files: Iterable[tuple[str, bytes, int]],
    ignore: Iterable[str] = (),
) -> tuple[IndexEntry, ...]:
    """Hash ``(path, data, mode)`` records into a canonical, path-sorted index.

    Ignored records are still validated; duplicate paths are rejected.
    """
    patterns = validate_patterns(ignore)
    seen: set[str] = set()
    entries = []
    for record in files:
        if not isinstance(record, tuple) or len(record) != 3:
            raise DigestIndexError(f"record must be a (path, data, mode) tuple: {record!r}")
        path, data, mode = record
        validate_path(path)
        if not isinstance(data, (bytes, bytearray)):
            raise DigestIndexError(f"data for {path!r} must be bytes, got {type(data).__name__}")
        _validate_mode(mode)
        if path in seen:
            raise DigestIndexError(f"duplicate path: {path!r}")
        seen.add(path)
        if is_ignored(path, patterns):
            continue
        entries.append(IndexEntry(path, hashlib.sha256(data).hexdigest(), mode))
    return tuple(sorted(entries))


def _check_index(entries: Sequence[IndexEntry]) -> tuple[IndexEntry, ...]:
    """Validate entry types and uniqueness; return entries sorted by path."""
    if isinstance(entries, (str, bytes)):
        raise DigestIndexError("index must be a sequence of IndexEntry")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError(f"index items must be IndexEntry, got {type(entry).__name__}")
        if entry.path in seen:
            raise DigestIndexError(f"duplicate path: {entry.path!r}")
        seen.add(entry.path)
    return tuple(sorted(entries))


def format_index(entries: Sequence[IndexEntry]) -> str:
    """Serialize an index to canonical text; an empty index is ``""``."""
    return "".join(f"{e.digest} {e.mode:06o} {e.path}\n" for e in _check_index(entries))


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse canonical index text, rejecting anything :func:`format_index` would not emit."""
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number}: malformed record {line!r}")
        try:
            entry = IndexEntry(match["path"], match["digest"], int(match["mode"], 8))
        except DigestIndexError as exc:
            raise DigestIndexError(f"line {number}: {exc}") from None
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number}: paths must be unique and sorted: {entry.path!r}")
        entries.append(entry)
    return tuple(entries)


def index_digest(entries: Sequence[IndexEntry]) -> str:
    """Return the SHA-256 of the canonical text form of ``entries``."""
    return hashlib.sha256(format_index(entries).encode("utf-8")).hexdigest()


def diff_indexes(old: Sequence[IndexEntry], new: Sequence[IndexEntry]) -> IndexDiff:
    """Compare two indexes, pairing equal-content removals and additions as renames."""
    old_by_path = {e.path: e for e in _check_index(old)}
    new_by_path = {e.path: e for e in _check_index(new)}

    modified = []
    mode_changed = []
    for path in sorted(old_by_path.keys() & new_by_path.keys()):
        before, after = old_by_path[path], new_by_path[path]
        if before.digest != after.digest:
            modified.append(Change(before, after))
        elif before.mode != after.mode:
            mode_changed.append(Change(before, after))

    removed = [old_by_path[p] for p in sorted(old_by_path.keys() - new_by_path.keys())]
    added = [new_by_path[p] for p in sorted(new_by_path.keys() - old_by_path.keys())]

    candidates: dict[tuple[str, int], list[IndexEntry]] = {}
    for entry in added:
        candidates.setdefault((entry.digest, entry.mode), []).append(entry)
    renamed = []
    unpaired_removed = []
    for entry in removed:
        pool = candidates.get((entry.digest, entry.mode))
        if pool:
            target = pool.pop(0)
            renamed.append(Rename(entry.path, target.path, entry.digest, entry.mode))
        else:
            unpaired_removed.append(entry)
    paired_targets = {r.new_path for r in renamed}

    return IndexDiff(
        added=tuple(e for e in added if e.path not in paired_targets),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
