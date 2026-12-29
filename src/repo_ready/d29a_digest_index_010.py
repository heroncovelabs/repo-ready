"""Build canonical SHA-256 file indexes and diff them.

``build_index`` walks a directory and records, for every regular file that is
not matched by an ignore glob, its POSIX-style relative path, SHA-256 digest,
byte size and permission bits.  Symbolic links are skipped and never followed.
Entries are always sorted by path, so the same tree always yields an identical
``DigestIndex``.

``diff_indexes`` compares two indexes and reports added, removed, modified
(content or size changed), and mode-changed paths.  Removed and added files
with identical content (and, when mode checks are on, identical mode) are
paired as renames.

All public constructors validate their inputs and raise ``DigestIndexError``
(a ``ValueError``) for malformed values, or ``TypeError`` for wrong types.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised when an index, entry, root directory, or glob is invalid."""


@dataclass(frozen=True)
class FileEntry:
    """One regular file: POSIX relative ``path``, lowercase hex ``sha256``, ``size`` and ``mode``."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str):
            raise TypeError("path must be a str")
        if not self.path or "\\" in self.path or "\x00" in self.path:
            raise DigestIndexError(f"invalid path: {self.path!r}")
        if self.path.startswith("/"):
            raise DigestIndexError(f"path must be relative: {self.path!r}")
        if any(part in ("", ".", "..") for part in self.path.split("/")):
            raise DigestIndexError(f"invalid path segment in: {self.path!r}")
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if len(self.sha256) != 64 or not set(self.sha256) <= _HEX_DIGITS:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise TypeError("size must be an int")
        if self.size < 0:
            raise DigestIndexError(f"size must be non-negative: {self.size}")
        if isinstance(self.mode, bool) or not isinstance(self.mode, int):
            raise TypeError("mode must be an int")
        if not 0 <= self.mode <= _MAX_MODE:
            raise DigestIndexError(f"mode out of range: {self.mode:o}")


@dataclass(frozen=True)
class DigestIndex:
    """Canonical, path-sorted tuple of ``FileEntry`` values with unique paths."""

    entries: tuple[FileEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError("entries must contain only FileEntry values")
        paths = [entry.path for entry in self.entries]
        if paths != sorted(set(paths)):
            raise DigestIndexError("entries must have unique paths sorted ascending")

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class DigestDiff:
    """Differences between an old and a new ``DigestIndex``; all tuples are sorted.

    ``renamed`` holds ``(old_path, new_path)`` pairs.  A path appears in at most
    one of the fields.  ``modified`` takes precedence over ``mode_changed``.
    """

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[tuple[str, str], ...]

    @property
    def is_clean(self) -> bool:
        """True when the two indexes contain no differences at all."""
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _validate_patterns(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, (str, bytes)):
        raise TypeError("ignore must be an iterable of glob strings, not a single string")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError("ignore globs must be str")
        if not pattern.strip():
            raise DigestIndexError("ignore globs must be non-empty")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    for pattern in patterns:
        if fnmatch.fnmatchcase(rel, pattern):
            return True
        if "/" not in pattern and fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    A glob is matched against the POSIX relative path and, when it contains no
    ``/``, also against the bare file name.  Ignored directories are pruned.
    Symlinks are skipped.  ``DigestIndexError`` is raised if ``root`` is not a
    directory or a glob is empty.
    """
    base = Path(root)
    patterns = _validate_patterns(ignore)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {base.name!r}")

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        kept_dirs = []
        for name in sorted(dirnames):
            full = Path(dirpath, name)
            if full.is_symlink():
                continue
            if _is_ignored(full.relative_to(base).as_posix(), patterns):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            full = Path(dirpath, name)
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, patterns):
                continue
            sha, size = _hash_file(full)
            mode = stat.S_IMODE(full.stat().st_mode)
            entries.append(FileEntry(path=rel, sha256=sha, size=size, mode=mode))

    entries.sort(key=lambda entry: entry.path)
    return DigestIndex(entries=tuple(entries))


def diff_indexes(
    old: DigestIndex,
    new: DigestIndex,
    *,
    check_mode: bool = True,
    detect_renames: bool = True,
) -> DigestDiff:
    """Compare two indexes and return a deterministic ``DigestDiff``.

    With ``check_mode`` false, permission differences are ignored and renames
    pair files on content alone.  With ``detect_renames`` false, no pairs are
    reported and every moved file appears as one removal plus one addition.
    """
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("old and new must be DigestIndex values")

    old_map = {entry.path: entry for entry in old.entries}
    new_map = {entry.path: entry for entry in new.entries}
    only_old = sorted(set(old_map) - set(new_map))
    only_new = sorted(set(new_map) - set(old_map))

    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256 or before.size != after.size:
            modified.append(path)
        elif check_mode and before.mode != after.mode:
            mode_changed.append(path)

    def key(entry: FileEntry) -> tuple[str, int, int | None]:
        return (entry.sha256, entry.size, entry.mode if check_mode else None)

    pool: dict[tuple[str, int, int | None], list[str]] = defaultdict(list)
    for path in only_new:
        pool[key(new_map[path])].append(path)

    renamed: list[tuple[str, str]] = []
    removed: list[str] = []
    for path in only_old:
        candidates = pool.get(key(old_map[path])) if detect_renames else None
        if candidates:
            renamed.append((path, candidates.pop(0)))
        else:
            removed.append(path)

    added = sorted(path for paths in pool.values() for path in paths)
    return DigestDiff(
        added=tuple(added),
        removed=tuple(removed),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
