"""Build and diff canonical SHA-256 file indexes (variant d30a-140).

An index is a set of ``IndexEntry`` records, one per file, each holding a
canonical relative POSIX path, the lowercase hex SHA-256 digest of the file
contents, and its permission bits (``0o000``-``0o777``).  Indexes are always
returned sorted by path so the same inputs give identical results.

- ``build_index`` hashes in-memory ``(path, content, mode)`` records;
- ``index_directory`` hashes the regular files below a directory;
- ``render_index``/``parse_index`` convert to and from the canonical text form,
  one ``<sha256> <mode as 4 octal digits> <path>`` line per entry;
- ``diff_indexes`` reports added, removed, modified, mode-changed and renamed
  files, pairing a removed and an added file as a rename when their digests
  match.

Ignore globs are matched case-sensitively with ``fnmatch`` semantics.  A
pattern containing ``/`` is matched against the whole path (``*`` also
matches ``/``); any other pattern is matched against every path segment, so
``*.pyc`` ignores matching files and ``build`` ignores everything under a
``build`` directory.  Invalid input raises ``DigestIndexError``.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

MAX_MODE = 0o777
MAX_PATH_LENGTH = 4096

_CHUNK_SIZE = 1 << 16
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]")
_LINE_RE = re.compile(r"([0-9a-f]{64}) (0[0-7]{3}) (.+)")


class DigestIndexError(ValueError):
    """Raised when a path, digest, mode, record, pattern or index is invalid."""


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise DigestIndexError(f"path must be a string, got {type(path).__name__}")
    if not path or len(path) > MAX_PATH_LENGTH:
        raise DigestIndexError(f"path must be 1-{MAX_PATH_LENGTH} characters long")
    if _CONTROL_RE.search(path) or "\\" in path:
        raise DigestIndexError(f"path contains a control character or backslash: {path!r}")
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise DigestIndexError(f"path is not a canonical relative POSIX path: {path!r}")
    return path


def _validate_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise DigestIndexError(f"mode must be an integer, got {type(mode).__name__}")
    if not 0 <= mode <= MAX_MODE:
        raise DigestIndexError(f"mode must be between 0o000 and 0o777, got {mode:#o}")
    return mode


@dataclass(frozen=True, order=True)
class IndexEntry:
    """One indexed file; entries order by path first."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex characters for {self.path!r}")
        _validate_mode(self.mode)


@dataclass(frozen=True)
class Change:
    """A file present in both indexes whose contents differ (mode may differ too)."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class ModeChange:
    """A file present in both indexes with identical contents but a new mode."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class Rename:
    """A removed file paired with an added file that has the same digest."""

    old: IndexEntry
    new: IndexEntry


@dataclass(frozen=True)
class IndexDiff:
    """Every difference between two indexes.

    ``added``/``removed``/``modified``/``mode_changed`` are sorted by path and
    ``renamed`` by old path.  Files counted as renames appear in no other list.
    """

    added: tuple[IndexEntry, ...]
    removed: tuple[IndexEntry, ...]
    modified: tuple[Change, ...]
    mode_changed: tuple[ModeChange, ...]
    renamed: tuple[Rename, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise DigestIndexError("ignore must be an iterable of patterns, not a single string")
    patterns = tuple(ignore)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern or _CONTROL_RE.search(pattern):
            raise DigestIndexError(f"ignore pattern must be a non-empty single-line string: {pattern!r}")
    return patterns


def is_ignored(path: str, ignore: Iterable[str] = ()) -> bool:
    """Return whether ``path`` matches any of the ``ignore`` globs."""
    path = _validate_path(path)
    parts = path.split("/")
    for pattern in _validate_patterns(ignore):
        if "/" in pattern:
            if fnmatchcase(path, pattern):
                return True
        elif any(fnmatchcase(part, pattern) for part in parts):
            return True
    return False


def build_index(records: Iterable[tuple[str, bytes, int]], ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Hash ``(path, content, mode)`` records into an index sorted by path.

    Every record is validated, including ignored ones; duplicate paths are
    rejected.
    """
    patterns = _validate_patterns(ignore)
    entries: dict[str, IndexEntry] = {}
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, tuple) or len(record) != 3:
            raise DigestIndexError(f"record must be a (path, content, mode) tuple, got {record!r}")
        path, content, mode = record
        path = _validate_path(path)
        if not isinstance(content, bytes):
            raise DigestIndexError(f"content must be bytes for {path!r}")
        mode = _validate_mode(mode)
        if path in seen:
            raise DigestIndexError(f"duplicate path: {path!r}")
        seen.add(path)
        if not is_ignored(path, patterns):
            entries[path] = IndexEntry(path, hashlib.sha256(content).hexdigest(), mode)
    return tuple(sorted(entries.values()))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def index_directory(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> tuple[IndexEntry, ...]:
    """Index the regular files below ``root``, sorted by relative path.

    Symlinks are neither followed nor indexed, other special files are
    skipped, and ignored directories are not descended into.
    """
    patterns = _validate_patterns(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {str(base)!r}")
    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        relative_dir = current.relative_to(base).as_posix()
        prefix = "" if relative_dir == "." else relative_dir + "/"
        dirnames[:] = sorted(name for name in dirnames if not is_ignored(prefix + name, patterns))
        for name in filenames:
            relative = _validate_path(prefix + name)
            if is_ignored(relative, patterns):
                continue
            info = (current / name).lstat()
            if stat.S_ISREG(info.st_mode):
                mode = stat.S_IMODE(info.st_mode) & MAX_MODE
                entries.append(IndexEntry(relative, _hash_file(current / name), mode))
    return tuple(sorted(entries))


def _as_index(entries: Iterable[IndexEntry], name: str) -> dict[str, IndexEntry]:
    index: dict[str, IndexEntry] = {}
    for entry in entries:
        if not isinstance(entry, IndexEntry):
            raise DigestIndexError(f"{name} must contain only IndexEntry items, got {type(entry).__name__}")
        if entry.path in index:
            raise DigestIndexError(f"duplicate path in {name}: {entry.path!r}")
        index[entry.path] = entry
    return index


def render_index(entries: Iterable[IndexEntry]) -> str:
    """Return the canonical text form: one line per entry, sorted by path."""
    index = _as_index(entries, "entries")
    return "".join(f"{entry.sha256} {entry.mode:04o} {entry.path}\n" for entry in sorted(index.values()))


def parse_index(text: str) -> tuple[IndexEntry, ...]:
    """Parse the canonical text form produced by ``render_index``.

    Every line must end with ``\\n``; blank lines, ``\\r``, unsorted or
    duplicate paths are rejected so only canonical text is accepted.
    """
    if not isinstance(text, str):
        raise DigestIndexError(f"index text must be a string, got {type(text).__name__}")
    if not text:
        return ()
    if not text.endswith("\n"):
        raise DigestIndexError("index text must end with a newline")
    entries: list[IndexEntry] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise DigestIndexError(f"line {number} is malformed")
        sha256, mode, path = match.groups()
        entry = IndexEntry(path, sha256, int(mode, 8))
        if entries and entry.path <= entries[-1].path:
            raise DigestIndexError(f"line {number} is a duplicate or out of order: {path!r}")
        entries.append(entry)
    return tuple(entries)


def diff_indexes(old: Iterable[IndexEntry], new: Iterable[IndexEntry]) -> IndexDiff:
    """Compare two indexes, pairing same-digest removals and additions as renames.

    Within one digest, removed and added paths are paired in sorted order;
    any surplus stays in ``removed`` or ``added``.
    """
    before = _as_index(old, "old")
    after = _as_index(new, "new")
    modified: list[Change] = []
    mode_changed: list[ModeChange] = []
    for path in sorted(before.keys() & after.keys()):
        a, b = before[path], after[path]
        if a.sha256 != b.sha256:
            modified.append(Change(a, b))
        elif a.mode != b.mode:
            mode_changed.append(ModeChange(path, a.mode, b.mode))

    removed_by_digest: dict[str, list[IndexEntry]] = {}
    for path in sorted(before.keys() - after.keys()):
        removed_by_digest.setdefault(before[path].sha256, []).append(before[path])
    added: list[IndexEntry] = []
    renamed: list[Rename] = []
    for path in sorted(after.keys() - before.keys()):
        candidates = removed_by_digest.get(after[path].sha256)
        if candidates:
            renamed.append(Rename(candidates.pop(0), after[path]))
        else:
            added.append(after[path])
    removed = sorted(entry for entries in removed_by_digest.values() for entry in entries)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(sorted(renamed, key=lambda rename: rename.old.path)),
    )
