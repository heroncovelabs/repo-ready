"""Build and diff canonical SHA-256 file indexes of a directory tree.

``build_index`` walks a directory and records, for every regular file that is
not ignored, its POSIX relative path, SHA-256 digest, size and permission bits.
Ignore patterns are ``fnmatch`` globs matched against the relative path and
against the basename, and they also prune matching directories.  Symbolic
links are never followed and are not indexed.

``DigestIndex`` always holds its entries sorted by path with unique paths, so
``canonical_text`` and ``index_digest`` are identical for identical contents
regardless of how the index was produced.

``diff_indexes`` reports added, removed, content-modified and mode-changed
paths.  A removed path and an added path with the same digest and mode are
paired as a rename; pairing is one-to-one and follows sorted path order.

Malformed values raise ``DigestIndexError`` (a ``ValueError``) and wrong types
raise ``TypeError``.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Iterable

_CHUNK_SIZE = 1 << 16
_HEX_DIGITS = frozenset("0123456789abcdef")
_MAX_MODE = 0o7777


class DigestIndexError(ValueError):
    """Raised when an index entry, pattern or directory is invalid."""


def _validate_path(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("path must be a str")
    if (
        not value
        or value.startswith("/")
        or any(ch in value for ch in ("\\", "\x00", "\n", "\r"))
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise DigestIndexError(f"invalid relative POSIX path: {value!r}")
    return value


def _validate_int(value: object, name: str, low: int, high: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < low or (high is not None and value > high):
        raise DigestIndexError(f"{name} out of range: {value}")
    return value


@dataclass(frozen=True)
class FileEntry:
    """One indexed regular file."""

    path: str
    sha256: str
    size: int
    mode: int

    def __post_init__(self) -> None:
        _validate_path(self.path)
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if len(self.sha256) != 64 or any(c not in _HEX_DIGITS for c in self.sha256):
            raise DigestIndexError(f"sha256 must be 64 lowercase hex digits: {self.sha256!r}")
        _validate_int(self.size, "size", 0, None)
        _validate_int(self.mode, "mode", 0, _MAX_MODE)


@dataclass(frozen=True)
class DigestIndex:
    """Immutable, path-sorted collection of unique ``FileEntry`` objects."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple")
        for entry in self.entries:
            if not isinstance(entry, FileEntry):
                raise TypeError("entries must contain only FileEntry objects")
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        paths = [e.path for e in ordered]
        for previous, current in zip(paths, paths[1:]):
            if previous == current:
                raise DigestIndexError(f"duplicate path in index: {current!r}")
        object.__setattr__(self, "entries", ordered)

    def paths(self) -> tuple[str, ...]:
        return tuple(e.path for e in self.entries)


@dataclass(frozen=True)
class RenamePair:
    """A removed path and the added path that holds the same content and mode."""

    old: str
    new: str


@dataclass(frozen=True)
class IndexDiff:
    """Differences between two indexes; every tuple is sorted."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    modified: tuple[str, ...]
    mode_changed: tuple[str, ...]
    renamed: tuple[RenamePair, ...]

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed or self.modified or self.mode_changed)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_ignored(rel: str, patterns: tuple[str, ...]) -> bool:
    basename = rel.rsplit("/", 1)[-1]
    return any(fnmatchcase(rel, p) or fnmatchcase(basename, p) for p in patterns)


def _normalise_ignore(ignore: Iterable[str]) -> tuple[str, ...]:
    if isinstance(ignore, str):
        raise TypeError("ignore must be an iterable of glob strings, not a str")
    patterns = []
    for pattern in ignore:
        if not isinstance(pattern, str):
            raise TypeError("ignore patterns must be str")
        if not pattern or "\x00" in pattern:
            raise DigestIndexError(f"invalid ignore pattern: {pattern!r}")
        patterns.append(pattern)
    return tuple(patterns)


def build_index(root: str | os.PathLike[str], ignore: Iterable[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that does not match ``ignore``."""
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like")
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError(f"root is not a directory: {base}")
    patterns = _normalise_ignore(ignore)

    entries: list[FileEntry] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames
            if not _is_ignored((current / d).relative_to(base).as_posix(), patterns)
        )
        for name in sorted(filenames):
            full = current / name
            rel = full.relative_to(base).as_posix()
            if _is_ignored(rel, patterns) or full.is_symlink() or not full.is_file():
                continue
            st = full.stat()
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_sha256_of(full),
                    size=st.st_size,
                    mode=stat.S_IMODE(st.st_mode),
                )
            )
    return DigestIndex(tuple(entries))


def canonical_text(index: DigestIndex) -> str:
    """Return one ``sha256  mode  size  path`` line per entry, path-sorted."""
    if not isinstance(index, DigestIndex):
        raise TypeError("index must be a DigestIndex")
    return "".join(
        f"{e.sha256}  {e.mode:04o}  {e.size}  {e.path}\n" for e in index.entries
    )


def index_digest(index: DigestIndex) -> str:
    """SHA-256 hex digest of ``canonical_text(index)``."""
    return hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()


def diff_indexes(old: DigestIndex, new: DigestIndex) -> IndexDiff:
    """Compare two indexes and pair renamed files."""
    if not isinstance(old, DigestIndex) or not isinstance(new, DigestIndex):
        raise TypeError("both arguments must be DigestIndex instances")
    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}

    removed_paths = [p for p in sorted(old_map) if p not in new_map]
    added_paths = [p for p in sorted(new_map) if p not in old_map]

    common = sorted(set(old_map) & set(new_map))
    modified = [
        p for p in common
        if old_map[p].sha256 != new_map[p].sha256 or old_map[p].size != new_map[p].size
    ]
    mode_changed = [p for p in common if old_map[p].mode != new_map[p].mode]

    pool: dict[tuple[str, int], list[str]] = {}
    for p in added_paths:
        pool.setdefault((new_map[p].sha256, new_map[p].mode), []).append(p)

    renamed: list[RenamePair] = []
    for p in removed_paths:
        candidates = pool.get((old_map[p].sha256, old_map[p].mode))
        if candidates:
            renamed.append(RenamePair(old=p, new=candidates.pop(0)))

    paired_old = {r.old for r in renamed}
    paired_new = {r.new for r in renamed}
    return IndexDiff(
        added=tuple(p for p in added_paths if p not in paired_new),
        removed=tuple(p for p in removed_paths if p not in paired_old),
        modified=tuple(modified),
        mode_changed=tuple(mode_changed),
        renamed=tuple(renamed),
    )
