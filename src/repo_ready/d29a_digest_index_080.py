"""Build and diff canonical SHA-256 file indexes (variant d29a-080).

``build_index`` walks a directory tree and records, for every regular file, its
POSIX-style relative path, SHA-256 content digest and permission bits.  Symbolic
links are skipped rather than followed.  Files matching any ignore glob are
left out; a glob matches when it matches the full relative path or the final
path component (``fnmatch`` semantics, case-sensitive).

``diff_indexes`` compares two indexes and reports added, removed, modified
(content changed), and mode-changed files.  Removed and added files whose
content (and, when ``check_mode`` is true, permission bits) are identical are
paired as renames.  Every result is sorted, so identical inputs always produce
identical output.

Malformed arguments or records raise ``DigestIndexError`` (a ``ValueError``)
whose message names only the offending argument, never file contents.  The
module uses only the standard library.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Union

__all__ = [
    "DigestIndexError",
    "IndexEntry",
    "FileIndex",
    "IndexDiff",
    "RenamePair",
    "ModeChange",
    "ModifiedFile",
    "build_index",
    "diff_indexes",
]

_CHUNK_SIZE = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_MODE = 0o7777

PathInput = Union[str, "os.PathLike[str]"]


class DigestIndexError(ValueError):
    """Raised for invalid arguments, malformed records, or unreadable trees."""


def _check_int_mode(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DigestIndexError(f"{name} must be an int, not {type(value).__name__}")
    if not 0 <= value <= _MAX_MODE:
        raise DigestIndexError(f"{name} must be between 0 and 0o7777")
    return value


def _check_relpath(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise DigestIndexError(f"{name} must be a str, not {type(value).__name__}")
    if not value or "\\" in value or "\x00" in value:
        raise DigestIndexError(f"{name} is not a valid relative POSIX path")
    if value.startswith("/"):
        raise DigestIndexError(f"{name} must be relative")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise DigestIndexError(f"{name} must not contain empty, '.' or '..' components")
    return value


@dataclass(frozen=True)
class IndexEntry:
    """One regular file: relative POSIX ``path``, lowercase hex ``sha256``, and ``mode``."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_relpath(self.path, "path")
        if not isinstance(self.sha256, str) or _HEX64.fullmatch(self.sha256) is None:
            raise DigestIndexError("sha256 must be 64 lowercase hex characters")
        _check_int_mode(self.mode, "mode")


@dataclass(frozen=True)
class FileIndex:
    """An immutable index of ``IndexEntry`` records, sorted by path, with unique paths."""

    entries: tuple[IndexEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, (tuple, list)):
            raise DigestIndexError("entries must be a tuple or list of IndexEntry")
        for item in self.entries:
            if not isinstance(item, IndexEntry):
                raise DigestIndexError("every entry must be an IndexEntry")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        paths = [e.path for e in ordered]
        if len(set(paths)) != len(paths):
            raise DigestIndexError("duplicate paths in index")
        object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def as_mapping(self) -> dict[str, IndexEntry]:
        """Return a new ``{path: IndexEntry}`` dict."""
        return {e.path: e for e in self.entries}


@dataclass(frozen=True)
class RenamePair:
    """A file that moved from ``old_path`` to ``new_path`` with identical content."""

    old_path: str
    new_path: str
    sha256: str


@dataclass(frozen=True)
class ModifiedFile:
    """A path present in both indexes whose content digest differs."""

    path: str
    old_sha256: str
    new_sha256: str


@dataclass(frozen=True)
class ModeChange:
    """A path present in both indexes whose permission bits differ."""

    path: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Sorted differences between an old and a new ``FileIndex``."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    modified: tuple[ModifiedFile, ...] = ()
    mode_changed: tuple[ModeChange, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default=())

    @property
    def is_clean(self) -> bool:
        """True when nothing was added, removed, renamed, modified, or mode-changed."""
        return not (
            self.added or self.removed or self.renamed or self.modified or self.mode_changed
        )


def _parse_ignore(ignore: object) -> tuple[str, ...]:
    if ignore is None:
        return ()
    if isinstance(ignore, (str, bytes)) or not isinstance(ignore, (tuple, list)):
        raise DigestIndexError("ignore must be a tuple or list of glob strings")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str) or not pattern:
            raise DigestIndexError("every ignore glob must be a non-empty str")
        patterns.append(pattern)
    return tuple(patterns)


def _is_ignored(relpath: str, patterns: tuple[str, ...]) -> bool:
    name = relpath.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatchcase(relpath, p) or fnmatch.fnmatchcase(name, p) for p in patterns
    )


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index(root: PathInput, ignore: tuple[str, ...] | list[str] | None = None) -> FileIndex:
    """Walk ``root`` and return its ``FileIndex``.

    ``root`` must be an existing directory given as ``str`` or ``os.PathLike``.
    ``ignore`` is an optional tuple or list of glob strings (``None`` means none).
    Symbolic links are not followed or recorded.
    """
    if isinstance(root, bool) or not isinstance(root, (str, os.PathLike)):
        raise DigestIndexError("root must be a str or path-like object")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root must be an existing directory")
    patterns = _parse_ignore(ignore)

    entries: list[IndexEntry] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            if full.is_symlink() or not full.is_file():
                continue
            rel = PurePosixPath(full.relative_to(base)).as_posix()
            if _is_ignored(rel, patterns):
                continue
            try:
                digest = _digest(full)
                mode = full.stat().st_mode & _MAX_MODE
            except OSError as exc:
                raise DigestIndexError(f"cannot read file {rel!r}: {exc.strerror}") from None
            entries.append(IndexEntry(path=rel, sha256=digest, mode=mode))
    return FileIndex(tuple(entries))


def _require_index(value: object, name: str) -> FileIndex:
    if not isinstance(value, FileIndex):
        raise DigestIndexError(f"{name} must be a FileIndex")
    return value


def diff_indexes(old: FileIndex, new: FileIndex, *, check_mode: bool = True) -> IndexDiff:
    """Compare two indexes and return a sorted ``IndexDiff``.

    With ``check_mode`` true, permission-bit differences are reported as
    ``mode_changed``; otherwise modes are ignored entirely.  A removed path and
    an added path with the same digest (and, when ``check_mode`` is true, the
    same mode) are reported as a rename.  Pairing is one-to-one and follows
    sorted path order.
    """
    old = _require_index(old, "old")
    new = _require_index(new, "new")
    if not isinstance(check_mode, bool):
        raise DigestIndexError("check_mode must be a bool")

    old_map = old.as_mapping()
    new_map = new.as_mapping()
    common = sorted(old_map.keys() & new_map.keys())
    removed_paths = sorted(old_map.keys() - new_map.keys())
    added_paths = sorted(new_map.keys() - old_map.keys())

    modified: list[ModifiedFile] = []
    mode_changed: list[ModeChange] = []
    for path in common:
        o, n = old_map[path], new_map[path]
        if o.sha256 != n.sha256:
            modified.append(ModifiedFile(path, o.sha256, n.sha256))
        if check_mode and o.mode != n.mode:
            mode_changed.append(ModeChange(path, o.mode, n.mode))

    def _key(e: IndexEntry) -> tuple[str, int]:
        return (e.sha256, e.mode if check_mode else -1)

    available: dict[tuple[str, int], list[str]] = {}
    for path in added_paths:
        available.setdefault(_key(new_map[path]), []).append(path)

    renamed: list[RenamePair] = []
    paired_old: set[str] = set()
    paired_new: set[str] = set()
    for path in removed_paths:
        candidates = available.get(_key(old_map[path]))
        if candidates:
            target = candidates.pop(0)
            renamed.append(RenamePair(path, target, old_map[path].sha256))
            paired_old.add(path)
            paired_new.add(target)

    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
