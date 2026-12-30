"""Canonical SHA-256 file indexes, diffs, and rename pairing (variant d30a-030).

``build_index`` walks a directory and records, for every regular file that is
not ignored, its POSIX relative path, SHA-256 digest, permission bits, and
size.  ``diff_indexes`` compares two indexes and reports added, removed,
content-modified, and permission-changed paths, plus renames: a removed path
and an added path with the same digest are paired one-to-one.

Everything is deterministic: entries are sorted by path (code point order),
and every tuple in a result is sorted the same way.  Symbolic links are not
followed and are not recorded.  Invalid arguments raise ``DigestIndexError``
(a ``ValueError``) naming the offending argument, never file contents.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fnmatch import fnmatchcase
from os import PathLike

__all__ = [
    "DigestIndexError",
    "FileDigest",
    "DigestIndex",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "diff_indexes",
]

_CHUNK_SIZE = 1 << 16
_HEX = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised when an argument or record is malformed."""


def _check_str(value: object, what: str) -> str:
    if type(value) is not str:
        raise DigestIndexError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _check_int(value: object, what: str) -> int:
    if type(value) is not int:
        raise DigestIndexError(f"{what} must be an int, not {type(value).__name__}")
    return value


def _check_rel_path(value: object, what: str = "path") -> str:
    path = _check_str(value, what)
    if not path:
        raise DigestIndexError(f"{what} must not be empty")
    if "\x00" in path or "\\" in path:
        raise DigestIndexError(f"{what} must not contain NUL or backslash")
    if path.startswith("/"):
        raise DigestIndexError(f"{what} must be relative")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise DigestIndexError(f"{what} has an empty, '.' or '..' component")
    return path


def _check_pattern(value: object) -> str:
    pattern = _check_str(value, "ignore pattern")
    if not pattern or "\x00" in pattern:
        raise DigestIndexError("ignore pattern must be non-empty and contain no NUL")
    return pattern


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    """True when ``rel`` or one of its parent directories matches a pattern.

    A pattern without ``/`` also matches any single path component, so
    ``"*.pyc"`` or ``"build"`` apply at every depth.
    """
    if not patterns:
        return False
    parts = rel.split("/")
    for pattern in patterns:
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            if fnmatchcase(prefix, pattern):
                return True
            if "/" not in pattern and fnmatchcase(parts[end - 1], pattern):
                return True
    return False


@dataclass(frozen=True)
class FileDigest:
    """One indexed regular file."""

    path: str
    sha256: str
    mode: int
    size: int

    def __post_init__(self) -> None:
        _check_rel_path(self.path)
        if type(self.sha256) is not str or len(self.sha256) != 64 or not set(self.sha256) <= _HEX:
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        mode = _check_int(self.mode, "mode")
        if not 0 <= mode <= _MAX_MODE:
            raise DigestIndexError("mode must be between 0 and 0o7777")
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError("size must be non-negative")


@dataclass(frozen=True)
class DigestIndex:
    """A canonical index: entries sorted by path with unique paths."""

    entries: tuple[FileDigest, ...] = ()

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise DigestIndexError("entries must be a tuple of FileDigest")
        for entry in self.entries:
            if type(entry) is not FileDigest:
                raise DigestIndexError("entries must contain only FileDigest records")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("entries contain duplicate paths")
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[FileDigest]:
        return iter(self.entries)

    def get(self, path: str) -> FileDigest | None:
        """Return the record for ``path`` or ``None`` when absent."""
        _check_rel_path(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A file removed at ``old_path`` and added at ``new_path`` with equal content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from an old index to a new index, all tuples sorted."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _digest_file(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    ``ignore`` is an iterable of ``fnmatch``-style patterns matched against
    POSIX relative paths and their parent directories.  ``None`` is not
    accepted; pass an empty tuple for no patterns.
    """
    if not isinstance(root, (str, PathLike)):
        raise DigestIndexError("root must be a str or path-like object")
    root_str = os.fspath(root)
    if type(root_str) is not str or not root_str:
        raise DigestIndexError("root must be a non-empty path")
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise DigestIndexError("ignore must be an iterable of glob strings")
    patterns = tuple(_check_pattern(p) for p in ignore)
    if not os.path.isdir(root_str):
        raise DigestIndexError("root must be an existing directory")

    entries: list[FileDigest] = []
    for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_str)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        kept_dirs = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if not _is_ignored(rel, patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            full = os.path.join(dirpath, name)
            if _is_ignored(rel, patterns):
                continue
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            sha, size = _digest_file(full)
            entries.append(FileDigest(rel, sha, stat.S_IMODE(st.st_mode), size))
    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(tuple(entries))


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes.

    A path present in both with different digests is ``modified``; with
    ``check_mode`` true, a different ``mode`` is reported in ``mode_changed``.
    Removed and added paths with equal digests are paired into ``renamed``
    (one-to-one, in path order); only unpaired paths remain in ``removed``
    and ``added``.
    """
    if type(old) is not DigestIndex or type(new) is not DigestIndex:
        raise DigestIndexError("old and new must be DigestIndex instances")
    if type(check_mode) is not bool:
        raise DigestIndexError("check_mode must be a bool")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}

    removed_entries = [old_map[p] for p in sorted(old_map.keys() - new_map.keys())]
    added_entries = [new_map[p] for p in sorted(new_map.keys() - old_map.keys())]

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        if check_mode and before.mode != after.mode:
            mode_changed.append(path)

    pool: dict[str, list[FileDigest]] = {}
    for entry in removed_entries:
        pool.setdefault(entry.sha256, []).append(entry)
    renamed: list[RenamePair] = []
    unpaired_added: list[str] = []
    paired_old: set[str] = set()
    for entry in added_entries:
        candidates = pool.get(entry.sha256)
        if candidates:
            source = candidates.pop(0)
            paired_old.add(source.path)
            renamed.append(RenamePair(source.path, entry.path, entry.sha256))
        else:
            unpaired_added.append(entry.path)
    unpaired_removed = [e.path for e in removed_entries if e.path not in paired_old]
    renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))

    return IndexDiff(
        added=tuple(unpaired_added),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
