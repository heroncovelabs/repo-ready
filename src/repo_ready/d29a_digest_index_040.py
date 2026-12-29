"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

An index maps every regular file under a root directory to its SHA-256 digest
and its permission bits.  Paths are stored as canonical POSIX-style relative
paths, and entries are always sorted by path, so two indexes built from the
same content compare equal regardless of walk order or platform.

* :func:`build_index` walks a directory.  Symlinks are never followed or
  indexed.  ``ignore`` takes :mod:`fnmatch` globs, matched case-sensitively
  against the relative path and against the bare file or directory name; a
  matching directory is pruned.
* :func:`index_from_records` builds an index from plain mappings, validating
  every record.
* :func:`diff_indexes` compares two indexes.  Files whose content moved to a
  new path are reported as renames when the old path disappears and an added
  path carries the same digest.  Pairing is deterministic: removed paths are
  visited in sorted order and each takes the first unpaired added path with the
  same digest in sorted order.  Empty files all share one digest, so renames
  between them are paired in path order.

Only the standard library is used.  Invalid input raises :class:`TypeError`
for wrong types and :class:`ValueError` for wrong values.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777
_CHUNK_SIZE = 1 << 16


def _check_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    if "\\" in path or "\x00" in path:
        raise ValueError(f"path must use '/' separators and no NUL: {path!r}")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"path must be canonical (no empty, '.' or '..' parts): {path!r}")
    return path


def _check_mode(mode: object) -> int:
    if isinstance(mode, bool) or not isinstance(mode, int):
        raise TypeError(f"mode must be an int, got {type(mode).__name__}")
    if not 0 <= mode <= _MAX_MODE:
        raise ValueError(f"mode must be permission bits between 0 and 0o7777: {mode!r}")
    return mode


def _check_patterns(ignore: object) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of glob strings")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError(f"ignore patterns must be str, got {type(pattern).__name__}")
        if not pattern.strip():
            raise ValueError("ignore patterns must not be empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(rel_path: str, name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(rel_path, pattern) or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


@dataclass(frozen=True)
class FileEntry:
    """One indexed regular file: canonical relative path, SHA-256 hex digest and permission bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be a str, got {type(self.sha256).__name__}")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")
        _check_mode(self.mode)


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of :class:`FileEntry` values, sorted by path with unique paths."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must be FileEntry, got {type(entry).__name__}")
        ordered = tuple(sorted(entries, key=lambda entry: entry.path))
        for previous, current in zip(ordered, ordered[1:]):
            if previous.path == current.path:
                raise ValueError(f"duplicate path in index: {current.path!r}")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        _check_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file that kept its digest but moved from ``old_path`` to ``new_path``."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted and paths are canonical."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def is_clean(self) -> bool:
        """True when the two indexes have no differences at all."""
        return not (
            self.added or self.removed or self.modified or self.mode_changed or self.renamed
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], *, ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that is not ignored.

    Raises ``FileNotFoundError`` when ``root`` does not exist and
    ``NotADirectoryError`` when it is not a directory.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a path, got {type(root).__name__}")
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"root is not a directory: {root_path}")
    patterns = _check_patterns(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not _is_ignored(
                (current / name).relative_to(root_path).as_posix(), name, patterns
            )
        )
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(root_path).as_posix()
            if _is_ignored(rel, name, patterns) or full.is_symlink() or not full.is_file():
                continue
            mode = stat.S_IMODE(os.lstat(full).st_mode)
            entries.append(FileEntry(rel, _sha256_file(full), mode))
    return DigestIndex(tuple(entries))


def index_from_records(records: Iterable[Mapping[str, object]]) -> DigestIndex:
    """Build an index from ``{"path", "sha256", "mode"}`` mappings, validating each one."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    entries: list[FileEntry] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"record must be a mapping, got {type(record).__name__}")
        missing = {"path", "sha256", "mode"} - set(record)
        if missing:
            raise ValueError(f"record is missing keys: {sorted(missing)}")
        entries.append(FileEntry(record["path"], record["sha256"], record["mode"]))  # type: ignore[arg-type]
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes and pair moved files as renames.

    ``modified`` lists paths present in both indexes whose digest changed.
    ``mode_changed`` lists paths whose permission bits changed; it is always
    empty when ``check_mode`` is false.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex values")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    common = sorted(old_map.keys() & new_map.keys())
    modified = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed: tuple[str, ...] = ()
    if check_mode:
        mode_changed = tuple(p for p in common if old_map[p].mode != new_map[p].mode)

    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_by_digest: dict[str, deque[str]] = {}
    for path in sorted(new_map.keys() - old_map.keys()):
        added_by_digest.setdefault(new_map[path].sha256, deque()).append(path)

    renamed: list[RenamePair] = []
    removed: list[str] = []
    for path in removed_paths:
        digest = old_map[path].sha256
        candidates = added_by_digest.get(digest)
        if candidates:
            renamed.append(RenamePair(path, candidates.popleft(), digest))
        else:
            removed.append(path)
    added = sorted(p for queue in added_by_digest.values() for p in queue)

    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )


__all__ = [
    "DigestIndex",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "index_from_records",
]
