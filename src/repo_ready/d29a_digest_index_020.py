"""Build and diff canonical SHA-256 file indexes.

Pure standard library.  :func:`build_index` walks a directory and returns an
:class:`DigestIndex`: one :class:`FileEntry` per regular file, keyed by its
POSIX-style path relative to the root, sorted by path.  Paths matching any
ignore glob (matched against the relative path and against each path
segment's full relative prefix via :mod:`fnmatch`) are skipped.

:func:`diff_indexes` compares two indexes and returns a :class:`IndexDiff`:

- ``added`` / ``removed``: paths present in only one index;
- ``modified``: paths whose content digest changed;
- ``mode_changed``: paths whose executable bit changed (content unchanged);
- ``renamed``: :class:`RenamePair` values pairing a removed path with an added
  path that has the same digest.  Pairing is greedy in sorted order, so the
  result is deterministic; a digest that occurs several times on either side
  pairs in sorted order and the leftovers stay as added/removed.

All inputs are validated; malformed input raises :class:`DigestIndexError`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CHUNK_SIZE",
    "DigestIndex",
    "DigestIndexError",
    "FileEntry",
    "IndexDiff",
    "RenamePair",
    "build_index",
    "diff_indexes",
    "hash_file",
]

CHUNK_SIZE = 1024 * 1024
_SHA256_HEX_LEN = 64
_HEX = frozenset("0123456789abcdef")


class DigestIndexError(ValueError):
    """Raised for malformed input, invalid globs or unreadable roots."""


@dataclass(frozen=True)
class FileEntry:
    """One indexed file: relative POSIX path, lowercase SHA-256 hex, and mode."""

    path: str
    sha256: str
    executable: bool = False

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str) or len(self.sha256) != _SHA256_HEX_LEN or not set(self.sha256) <= _HEX:
            raise DigestIndexError(f"sha256 must be 64 lowercase hex characters: {self.sha256!r}")
        if not isinstance(self.executable, bool):
            raise DigestIndexError(f"executable must be a bool, got {self.executable!r}")


@dataclass(frozen=True)
class DigestIndex:
    """An immutable, path-sorted collection of :class:`FileEntry` values."""

    entries: tuple[FileEntry, ...] = field(default=())

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        for entry in entries:
            if not isinstance(entry, FileEntry):
                raise DigestIndexError(f"index entries must be FileEntry, got {entry!r}")
        paths = [e.path for e in entries]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate paths in index")
        object.__setattr__(self, "entries", tuple(sorted(entries, key=lambda e: e.path)))

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None``."""
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None

    def to_dict(self) -> dict[str, dict[str, object]]:
        """Return ``{path: {"sha256": ..., "executable": ...}}`` in path order."""
        return {e.path: {"sha256": e.sha256, "executable": e.executable} for e in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new :class:`DigestIndex`."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    mode_changed: tuple[str, ...] = ()
    renamed: tuple[RenamePair, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.modified or self.mode_changed or self.renamed)


def _validate_path(path: object) -> None:
    if not isinstance(path, str) or not path:
        raise DigestIndexError(f"path must be a non-empty string, got {path!r}")
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise DigestIndexError(f"path must be a relative POSIX path: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"path has empty or dot segments: {path!r}")


def _validate_globs(globs: Iterable[str]) -> tuple[str, ...]:
    if isinstance(globs, str):
        raise DigestIndexError("ignore_globs must be an iterable of strings, not a string")
    result = []
    for glob in globs:
        if not isinstance(glob, str) or not glob.strip():
            raise DigestIndexError(f"ignore glob must be a non-empty string, got {glob!r}")
        result.append(glob.strip())
    return tuple(result)


def _is_ignored(rel: str, globs: tuple[str, ...]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    for glob in globs:
        if fnmatch.fnmatchcase(rel, glob) or fnmatch.fnmatchcase(name, glob):
            return True
    return False


def hash_file(path: str | os.PathLike[str]) -> str:
    """Return the lowercase SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(root: str | os.PathLike[str], ignore_globs: Iterable[str] = ()) -> DigestIndex:
    """Walk ``root`` and index every regular file not matched by ``ignore_globs``.

    Symbolic links are not followed.  Raises :class:`DigestIndexError` when
    ``root`` is not an existing directory or a glob is malformed.
    """
    globs = _validate_globs(ignore_globs)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not an existing directory: {str(root)!r}")
    entries: list[FileEntry] = []
    for current, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not os.path.islink(os.path.join(current, d)))
        for filename in sorted(filenames):
            full = os.path.join(current, filename)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            rel = Path(full).relative_to(base).as_posix()
            if _is_ignored(rel, globs):
                continue
            executable = bool(os.stat(full).st_mode & 0o111)
            entries.append(FileEntry(path=rel, sha256=hash_file(full), executable=executable))
    return DigestIndex(tuple(entries))


def _coerce(index: object, label: str) -> DigestIndex:
    if not isinstance(index, DigestIndex):
        raise DigestIndexError(f"{label} must be a DigestIndex, got {type(index).__name__}")
    return index


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and return their differences in sorted order."""
    old = _coerce(old, "old")
    new = _coerce(new, "new")
    old_map: Mapping[str, FileEntry] = {e.path: e for e in old.entries}
    new_map: Mapping[str, FileEntry] = {e.path: e for e in new.entries}

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)
    modified: list[str] = []
    mode_changed: list[str] = []
    for path in sorted(set(old_map) & set(new_map)):
        before, after = old_map[path], new_map[path]
        if before.sha256 != after.sha256:
            modified.append(path)
        elif before.executable != after.executable:
            mode_changed.append(path)

    renamed: list[RenamePair] = []
    available: dict[str, list[str]] = {}
    for path in added_paths:
        available.setdefault(new_map[path].sha256, []).append(path)
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for path in removed_paths:
        candidates = available.get(old_map[path].sha256)
        if candidates:
            new_path = candidates.pop(0)
            paired_old.add(path)
            paired_new.add(new_path)
            renamed.append(RenamePair(old_path=path, new_path=new_path, sha256=old_map[path].sha256))

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
