"""Canonical SHA-256 file indexes with ignore globs, mode checks and rename pairing.

``build_index`` walks a directory tree and records, for every regular file that
is not ignored, its POSIX relative path, SHA-256 digest, byte size and
permission bits.  ``make_index`` builds the same structure from already-known
``FileEntry`` records.  ``diff_indexes`` compares two indexes and reports
added, removed, modified and mode-changed paths, pairing a removed path with an
added path that has the same digest as a rename.

Everything is sorted by path, so equal inputs always give equal results.
Only the standard library is used.

Error contract: a value of the wrong Python type raises ``TypeError``; a value
of the right type that is malformed or out of range raises
``DigestIndexError`` (a ``ValueError`` subclass).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "ModeChange",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "make_index",
]

_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_CHUNK_SIZE = 1 << 16
_PERM_MASK = 0o777
_MAX_PERM = 0o7777


class DigestIndexError(ValueError):
    """Raised for malformed records, unsafe paths, bad globs or unreadable trees."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    return value


def _check_relpath(value: object, name: str = "path") -> str:
    text = _check_str(value, name)
    if not text:
        raise DigestIndexError(f"{name} must not be empty")
    if "\x00" in text or "\\" in text:
        raise DigestIndexError(f"{name} must not contain NUL or backslash: {text!r}")
    if text.startswith("/"):
        raise DigestIndexError(f"{name} must be relative: {text!r}")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} has an empty, '.' or '..' component: {text!r}")
    return text


def _check_glob(value: object) -> str:
    text = _check_str(value, "ignore pattern")
    if not text or "\x00" in text:
        raise DigestIndexError(f"invalid ignore pattern: {text!r}")
    return text


def _is_ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    """True when the path or any ancestor directory matches a pattern.

    Each pattern is matched against the full relative path and against the
    final name of every prefix, so ``"*.pyc"`` and ``"build"`` both work.
    """
    if not patterns:
        return False
    parts = relpath.split("/")
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        name = parts[depth - 1]
        for pattern in patterns:
            if fnmatch.fnmatchcase(prefix, pattern) or fnmatch.fnmatchcase(name, pattern):
                return True
    return False


def _normalize_ignore(ignore: Iterable[str] | None) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns")
    return tuple(sorted({_check_glob(item) for item in ignore}))


@dataclass(frozen=True)
class FileEntry:
    """One indexed regular file.

    ``mode`` holds the permission bits only (``0o000``..``0o7777``).
    ``sha256`` is 64 lowercase hex characters.  ``size`` is a byte count >= 0.
    """

    path: str
    sha256: str
    size: int
    mode: int = 0o644

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be str, not {type(self.sha256).__name__}")
        if _HEX_DIGEST.fullmatch(self.sha256) is None:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        size = _check_int(self.size, "size")
        if size < 0:
            raise DigestIndexError(f"size must be >= 0, got {size}")
        mode = _check_int(self.mode, "mode")
        if not 0 <= mode <= _MAX_PERM:
            raise DigestIndexError(f"mode must be between 0o0 and 0o7777, got {mode:o}")


@dataclass(frozen=True)
class DigestIndex:
    """Immutable index of unique paths, sorted by path."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple of FileEntry")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError(f"entries must hold FileEntry, not {type(entry).__name__}")
        paths = [entry.path for entry in self.entries]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate path in index")
        if paths != sorted(paths):
            raise DigestIndexError("entries must be sorted by path")

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when absent."""
        _check_relpath(path)
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def __len__(self) -> int:
        return len(self.entries)


def make_index(entries: Iterable[FileEntry] = ()) -> DigestIndex:
    """Build a canonical ``DigestIndex`` from ``FileEntry`` records."""
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Iterable):
        raise TypeError("entries must be an iterable of FileEntry")
    items = list(entries)
    for item in items:
        if not isinstance(item, FileEntry):
            raise TypeError(f"entries must hold FileEntry, not {type(item).__name__}")
    items.sort(key=lambda entry: entry.path)
    return DigestIndex(tuple(items))


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] | None = None) -> DigestIndex:
    """Index every regular file under ``root`` that is not ignored.

    ``ignore`` is an iterable of ``fnmatch`` globs.  A file is skipped when the
    glob matches its relative path or its name, or the name or path of any
    directory above it, so ``"build"`` prunes the whole ``build/`` tree.
    Symbolic links are not followed; an unignored symlink is an error because
    its content cannot be indexed canonically.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be str or PathLike, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {os.fspath(root)!r}")
    patterns = _normalize_ignore(ignore)
    found: list[FileEntry] = []

    def walk(directory: Path, prefix: str) -> None:
        with os.scandir(directory) as scan:
            children = sorted(scan, key=lambda item: item.name)
        for child in children:
            relpath = f"{prefix}{child.name}"
            if _is_ignored(relpath, patterns):
                continue
            if child.is_symlink():
                raise DigestIndexError(f"symbolic link is not indexable: {relpath!r}")
            if child.is_dir(follow_symlinks=False):
                walk(Path(child.path), relpath + "/")
            elif child.is_file(follow_symlinks=False):
                digest, size = _sha256_file(Path(child.path))
                mode = child.stat(follow_symlinks=False).st_mode & _PERM_MASK
                found.append(FileEntry(relpath, digest, size, mode))

    walk(base, "")
    return make_index(found)


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted.

    ``modified`` lists paths in both indexes whose digest or size differs.
    ``renamed`` pairs are taken out of ``added``/``removed``.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()
    unchanged: int = 0

    @property
    def identical(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed)


def diff_indexes(old: DigestIndex, new: DigestIndex, *, check_modes: bool = True) -> IndexDiff:
    """Compare two indexes.

    Mode changes are reported only when ``check_modes`` is true.  Renames pair
    each removed path with the first unpaired added path (in path order) that
    has the same SHA-256 digest and size.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex instances")
    if not isinstance(check_modes, bool):
        raise TypeError(f"check_modes must be bool, not {type(check_modes).__name__}")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    only_old = sorted(set(old_map) - set(new_map))
    only_new = sorted(set(new_map) - set(old_map))

    candidates: dict[tuple[str, int], list[str]] = {}
    for path in only_new:
        candidates.setdefault((new_map[path].sha256, new_map[path].size), []).append(path)

    renamed: list[RenamePair] = []
    removed: list[str] = []
    paired_new: set[str] = set()
    for path in only_old:
        key = (old_map[path].sha256, old_map[path].size)
        pool = candidates.get(key, [])
        if pool:
            target = pool.pop(0)
            paired_new.add(target)
            renamed.append(RenamePair(path, target, old_map[path].sha256))
        else:
            removed.append(path)
    added = [path for path in only_new if path not in paired_new]

    modified: list[str] = []
    mode_changed: list[ModeChange] = []
    unchanged = 0
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        content_same = before.sha256 == after.sha256 and before.size == after.size
        if not content_same:
            modified.append(path)
        if check_modes and before.mode != after.mode:
            mode_changed.append(ModeChange(path, before.mode, after.mode))
        if content_same and (not check_modes or before.mode == after.mode):
            unchanged += 1

    renamed.sort(key=lambda pair: (pair.old_path, pair.new_path))
    return IndexDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
        unchanged=unchanged,
    )
