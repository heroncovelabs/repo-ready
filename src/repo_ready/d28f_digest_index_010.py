"""Canonical SHA-256 file indexes, with ignore globs, mode checks and rename pairing.

Variant d28f-010.  Standard library only.

``build_index`` walks a directory tree and records, for every regular file, its
POSIX-style relative path, SHA-256 digest, permission bits (``st_mode & 0o777``)
and size.  Symbolic links, devices, sockets and other non-regular files are not
followed and not recorded.  Ignore globs are ``fnmatch`` patterns matched
case-sensitively against the relative path of each file or directory; a pattern
that matches a directory excludes everything beneath it.

``diff_indexes`` compares two indexes and reports added, removed, content-
modified and mode-changed paths.  A removed path and an added path with the same
digest are paired as a rename.  Every collection in the result is sorted, so the
same inputs always produce an identical ``IndexDiff``.

Errors: a wrong argument type raises ``TypeError``; a wrong value (malformed
record, duplicate path, missing directory, bad pattern) raises
``DigestIndexError``, which subclasses ``ValueError``.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Union

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
]

PathLike = Union[str, "os.PathLike[str]"]

_HEX_DIGITS = frozenset("0123456789abcdef")
_SHA256_HEX_LENGTH = 64
_MAX_MODE = 0o777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised when an index record, argument value or directory is invalid."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: normalised relative ``path``, lowercase hex ``sha256``, ``mode`` and ``size``."""

    path: str
    sha256: str
    mode: int = 0o644
    size: int = 0

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        _check_digest(self.sha256)
        if not _is_plain_int(self.mode):
            raise TypeError("mode must be an int")
        if not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"mode must be permission bits in 0..0o777, got {self.mode!r}")
        if not _is_plain_int(self.size):
            raise TypeError("size must be an int")
        if self.size < 0:
            raise DigestIndexError(f"size must be >= 0, got {self.size!r}")


@dataclass(frozen=True)
class DigestIndex:
    """An immutable set of ``FileEntry`` records with unique paths, sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (list, tuple)):
            raise TypeError("entries must be a list or tuple of FileEntry")
        seen: set[str] = set()
        for item in self.entries:
            if not isinstance(item, FileEntry):
                raise TypeError("every entry must be a FileEntry")
            if item.path in seen:
                raise DigestIndexError(f"duplicate path in index: {item.path!r}")
            seen.add(item.path)
        object.__setattr__(self, "entries", tuple(sorted(self.entries, key=lambda e: e.path)))

    def __len__(self) -> int:
        return len(self.entries)

    def paths(self) -> tuple[str, ...]:
        """Sorted relative paths in this index."""
        return tuple(entry.path for entry in self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when absent."""
        _check_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path that carry the same SHA-256 digest."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences from ``before`` to ``after``; every tuple is sorted.

    ``modified`` lists paths whose digest or size changed; ``mode_changed`` lists
    paths whose permission bits changed (a path may appear in both).  ``renamed``
    pairs are removed from ``removed`` and ``added``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default=())

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def build_index(root: PathLike, *, ignore: Iterable[str] | None = None) -> DigestIndex:
    """Hash every regular file under ``root`` into a canonical ``DigestIndex``.

    ``ignore`` is an iterable of non-empty glob patterns (``None`` means none).
    Symlinks are neither followed nor recorded.
    """
    root_path = _check_fspath(root)
    patterns = _check_patterns(ignore)
    if not os.path.isdir(root_path):
        raise DigestIndexError(f"root is not an existing directory: {root_path!r}")

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root_path)
        rel_dir = "" if rel_dir == os.curdir else rel_dir.replace(os.sep, "/")
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ignored(_join(rel_dir, d), patterns)
        )
        for name in sorted(filenames):
            rel = _join(rel_dir, name)
            if _is_ignored(rel, patterns):
                continue
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_hash_file(full),
                    mode=stat.S_IMODE(st.st_mode) & _MAX_MODE,
                    size=st.st_size,
                )
            )
    return DigestIndex(tuple(entries))


def diff_indexes(before: DigestIndex, after: DigestIndex) -> IndexDiff:
    """Compare two indexes; pair removed and added paths with equal digests as renames."""
    if not isinstance(before, DigestIndex) or not isinstance(after, DigestIndex):
        raise TypeError("before and after must be DigestIndex instances")

    old = {e.path: e for e in before.entries}
    new = {e.path: e for e in after.entries}
    removed_paths = sorted(p for p in old if p not in new)
    added_paths = sorted(p for p in new if p not in old)

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(old.keys() & new.keys()):
        a, b = old[path], new[path]
        if a.sha256 != b.sha256 or a.size != b.size:
            modified.append(path)
        if a.mode != b.mode:
            mode_changed.append(path)

    free_added = list(added_paths)
    renamed: list[RenamePair] = []
    unpaired_removed: list[str] = []
    for path in removed_paths:
        digest = old[path].sha256
        match = next((p for p in free_added if new[p].sha256 == digest), None)
        if match is None:
            unpaired_removed.append(path)
        else:
            free_added.remove(match)
            renamed.append(RenamePair(old_path=path, new_path=match, sha256=digest))

    return IndexDiff(
        added=tuple(free_added),
        removed=tuple(unpaired_removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )


# --- helpers -----------------------------------------------------------------


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_path(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value:
        raise DigestIndexError(f"{name} must not be empty")
    if "\x00" in value or "\\" in value:
        raise DigestIndexError(f"{name} contains a NUL or backslash: {value!r}")
    if value.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} has an empty, '.' or '..' component: {value!r}")


def _check_digest(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("sha256 must be a str")
    if len(value) != _SHA256_HEX_LENGTH or not set(value) <= _HEX_DIGITS:
        raise DigestIndexError("sha256 must be 64 lowercase hexadecimal characters")


def _check_fspath(value: object) -> str:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise TypeError("root must be a str or os.PathLike")
    if not value or "\x00" in value:
        raise DigestIndexError("root must be a non-empty path without NUL")
    return value


def _check_patterns(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError("ignore must be an iterable of str patterns or None")
    patterns: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError("every ignore pattern must be a str")
        if not item or "\x00" in item:
            raise DigestIndexError(f"invalid ignore pattern: {item!r}")
        patterns.append(item)
    return tuple(patterns)


def _join(rel_dir: str, name: str) -> str:
    return f"{rel_dir}/{name}" if rel_dir else name


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    """True when ``rel`` or any of its ancestor directories matches a pattern."""
    if not patterns:
        return False
    parts = PurePosixPath(rel).parts
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        if any(fnmatchcase(prefix, pattern) for pattern in patterns):
            return True
    return False


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()
