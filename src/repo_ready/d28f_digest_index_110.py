"""Canonical SHA-256 file indexes, ignore globs, mode checks and rename pairing.

``build_index`` walks a directory tree and returns a tuple of ``FileEntry``
records sorted by their POSIX relative path.  Symbolic links and non-regular
files are skipped, directories are never followed, and file contents are read
in chunks so large files are never loaded whole.

``diff_indexes`` compares two indexes and reports:

- paths only in the new index (``added``) and only in the old one (``removed``);
- paths present in both whose content digest changed (``modified``);
- paths present in both whose permission bits changed (``mode_changed``);
- rename pairs: a removed path and an added path with the same digest and
  size.  Pairing is greedy over paths sorted by name, so the result is
  deterministic.  Paired paths are removed from ``added``/``removed``.

Ignore globs apply to relative paths.  A pattern without ``/`` is matched
against every path component (so ``*.pyc`` or ``__pycache__`` excludes at any
depth); a pattern containing ``/`` is matched against the whole relative path
with ``fnmatch`` semantics (``*`` also matches ``/``).

Error policy: a value of the wrong type raises ``TypeError``; a right-typed
value that is malformed or out of range raises ``DigestIndexError``, which is a
``ValueError``.  Only ``None`` means "not given" for optional arguments.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "ModeChange",
    "RenamePair",
    "build_index",
    "diff_indexes",
]

_CHUNK_SIZE = 1 << 16
_MAX_MODE = 0o7777
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DigestIndexError(ValueError):
    """Raised when a value is malformed or out of range."""


def _check_int(name: str, value: object, low: int, high: int) -> int:
    if type(value) is not int:  # rejects bool and int subclasses
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not low <= value <= high:
        raise DigestIndexError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _check_relpath(value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"path must be a str, not {type(value).__name__}")
    if not value:
        raise DigestIndexError("path must not be empty")
    if "\x00" in value or "\\" in value:
        raise DigestIndexError(f"path contains a forbidden character: {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DigestIndexError(f"path is not valid UTF-8: {value!r}") from exc
    if value.startswith("/"):
        raise DigestIndexError(f"path must be relative: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has an empty, '.' or '..' segment: {value!r}")
    return value


@dataclass(frozen=True)
class FileEntry:
    """One regular file: relative POSIX ``path``, lowercase hex ``sha256``, ``size`` in bytes, permission bits ``mode``."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path)
        if type(self.sha256) is not str:
            raise TypeError(f"sha256 must be a str, not {type(self.sha256).__name__}")
        if _SHA256_RE.fullmatch(self.sha256) is None:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")
        _check_int("size", self.size, 0, (1 << 63) - 1)
        _check_int("mode", self.mode, 0, _MAX_MODE)


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with the same digest and size."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted by path."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def identical(self) -> bool:
        """True when no path was added, removed, modified, renamed or re-moded."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _compile_ignores(ignore: Iterable[str] | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split patterns into (component patterns, full-path patterns)."""
    if ignore is None:
        return (), ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, Iterable):
        raise TypeError("ignore must be an iterable of str patterns, or None")
    component: list[str] = []
    full: list[str] = []
    for pattern in ignore:
        if type(pattern) is not str:
            raise TypeError(f"ignore pattern must be a str, not {type(pattern).__name__}")
        if not pattern or "\x00" in pattern or "\\" in pattern:
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
        if pattern.startswith("/") or pattern.endswith("/"):
            raise DigestIndexError(f"ignore pattern must not start or end with '/': {pattern!r}")
        if "/" in pattern:
            full.append(pattern)
        else:
            component.append(pattern)
    return tuple(component), tuple(full)


def _is_ignored(relpath: str, component: tuple[str, ...], full: tuple[str, ...]) -> bool:
    if any(fnmatch.fnmatchcase(part, pat) for part in relpath.split("/") for pat in component):
        return True
    return any(fnmatch.fnmatchcase(relpath, pat) for pat in full)


def _digest_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] | None = None) -> tuple[FileEntry, ...]:
    """Index every regular file under ``root`` that no ignore pattern excludes.

    Returns entries sorted by path.  Raises ``TypeError`` for a wrong-typed
    argument, ``DigestIndexError`` if ``root`` is not an existing directory or
    a path under it cannot be represented.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError(f"root must be a str or PathLike, not {type(root).__name__}")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root)!r}")
    component, full = _compile_ignores(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            full_path = Path(dirpath) / name
            st = os.lstat(full_path)
            if not stat.S_ISREG(st.st_mode):  # skips symlinks, sockets, FIFOs, ...
                continue
            relpath = PurePosixPath(full_path.relative_to(base)).as_posix()
            if _is_ignored(relpath, component, full):
                continue
            digest, size = _digest_file(full_path)
            entries.append(FileEntry(relpath, digest, size, stat.S_IMODE(st.st_mode)))
    entries.sort(key=lambda e: e.path)
    return tuple(entries)


def _as_index(name: str, index: object) -> dict[str, FileEntry]:
    if isinstance(index, (str, bytes, Mapping)) or not isinstance(index, Iterable):
        raise TypeError(f"{name} must be an iterable of FileEntry records")
    result: dict[str, FileEntry] = {}
    for record in index:
        if not isinstance(record, FileEntry):
            raise TypeError(f"{name} holds a non-FileEntry record: {type(record).__name__}")
        if record.path in result:
            raise DigestIndexError(f"{name} lists path twice: {record.path!r}")
        result[record.path] = record
    return result


def diff_indexes(old: Iterable[FileEntry], new: Iterable[FileEntry]) -> IndexDiff:
    """Compare two indexes (e.g. from ``build_index``) and pair renames.

    Each argument must be an iterable of ``FileEntry`` with unique paths.
    """
    old_map = _as_index("old", old)
    new_map = _as_index("new", new)

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)
    common = sorted(p for p in old_map if p in new_map)

    modified = tuple(p for p in common if old_map[p].sha256 != new_map[p].sha256)
    mode_changed = tuple(
        ModeChange(p, old_map[p].mode, new_map[p].mode)
        for p in common
        if old_map[p].mode != new_map[p].mode
    )

    # Greedy rename pairing: each removed path takes the first unpaired added
    # path (in sorted order) with the same digest and size.
    unpaired_added = list(added_paths)
    renamed: list[RenamePair] = []
    still_removed: list[str] = []
    for old_path in removed_paths:
        old_entry = old_map[old_path]
        match = next(
            (
                cand
                for cand in unpaired_added
                if new_map[cand].sha256 == old_entry.sha256 and new_map[cand].size == old_entry.size
            ),
            None,
        )
        if match is None:
            still_removed.append(old_path)
            continue
        unpaired_added.remove(match)
        new_entry = new_map[match]
        renamed.append(RenamePair(old_path, match, old_entry.sha256, old_entry.mode, new_entry.mode))

    return IndexDiff(
        added=tuple(unpaired_added),
        removed=tuple(still_removed),
        modified=modified,
        mode_changed=mode_changed,
        renamed=tuple(renamed),
    )
