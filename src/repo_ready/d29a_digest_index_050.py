"""Canonical SHA-256 file indexes, their diffs, and mode checks (d29a-050).

``build_index`` walks a directory and records, for every regular file, its
repository-relative POSIX path, the SHA-256 digest of its bytes, and its
permission bits.  Symbolic links are not followed and are not indexed.  Files
matching any ignore glob are left out, and directories matching a glob are
pruned without being descended into.  Glob patterns are matched against the
relative POSIX path with :func:`fnmatch.fnmatchcase`, so ``*`` also matches
``/``.

``diff_indexes`` compares two indexes and reports added paths, removed paths,
modified paths (content, mode, or both), and renames.  A rename pairs a removed
path with an added path that has the same digest; pairs are formed in sorted
path order so the result is deterministic.

``find_mode_violations`` lists entries whose permission bits are not in an
allowed set.

The module uses only the standard library.  Wrong argument types raise
``TypeError``; wrong values, including malformed records, raise
``DigestIndexError``, a ``ValueError`` subclass.  Error messages name the
offending argument or field but never echo its value.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

__all__ = [
    "DigestIndexError",
    "FileEntry",
    "DigestIndex",
    "PathChange",
    "RenamePair",
    "IndexDiff",
    "build_index",
    "diff_indexes",
    "find_mode_violations",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_MODE_MASK = 0o7777
_CHUNK_SIZE = 1 << 16


class DigestIndexError(ValueError):
    """Raised for malformed records, invalid values, or unreadable trees."""


def _check_path(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str")
    if not value or "\\" in value or "\x00" in value:
        raise DigestIndexError(f"{what} is not a valid relative POSIX path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or value != pure.as_posix() or ".." in pure.parts or "." in pure.parts:
        raise DigestIndexError(f"{what} is not a canonical relative POSIX path")
    return value


def _check_sha256(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str")
    if _HEX64.fullmatch(value) is None:
        raise DigestIndexError(f"{what} must be 64 lowercase hex characters")
    return value


def _check_mode(value: object, what: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be an int")
    if value < 0 or value > _MODE_MASK:
        raise DigestIndexError(f"{what} must be permission bits between 0 and 0o7777")
    return value


def _check_globs(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("ignore must be a sequence of str patterns")
    globs = []
    for pattern in value:
        if type(pattern) is not str:
            raise TypeError("each ignore pattern must be a str")
        if not pattern:
            raise DigestIndexError("ignore patterns must not be empty")
        globs.append(pattern)
    return tuple(globs)


@dataclass(frozen=True)
class FileEntry:
    """One indexed regular file: canonical path, SHA-256 digest, permission bits."""

    path: str
    sha256: str
    mode: int

    def __post_init__(self) -> None:
        _check_path(self.path, "path")
        _check_sha256(self.sha256, "sha256")
        _check_mode(self.mode, "mode")


@dataclass(frozen=True)
class DigestIndex:
    """A set of entries sorted by path, with no duplicate paths."""

    entries: tuple[FileEntry, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple of FileEntry")
        seen: set[str] = set()
        for entry in self.entries:
            if type(entry) is not FileEntry:
                raise TypeError("entries must contain only FileEntry values")
            if entry.path in seen:
                raise DigestIndexError("duplicate path in index")
            seen.add(entry.path)
        ordered = tuple(sorted(self.entries, key=lambda e: e.path))
        if ordered != self.entries:
            object.__setattr__(self, "entries", ordered)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, path: str) -> FileEntry | None:
        """Return the entry for ``path`` or ``None`` when it is not indexed."""
        _check_path(path, "path")
        for entry in self.entries:
            if entry.path == path:
                return entry
        return None


@dataclass(frozen=True)
class PathChange:
    """A path present in both indexes whose digest, mode, or both differ."""

    path: str
    old: FileEntry
    new: FileEntry
    content_changed: bool
    mode_changed: bool


@dataclass(frozen=True)
class RenamePair:
    """A removed path and an added path with the same digest."""

    old_path: str
    new_path: str
    sha256: str
    old_mode: int
    new_mode: int


@dataclass(frozen=True)
class IndexDiff:
    """Differences between an old and a new index, all sorted by path."""

    added: tuple[FileEntry, ...] = ()
    removed: tuple[FileEntry, ...] = ()
    modified: tuple[PathChange, ...] = ()
    renamed: tuple[RenamePair, ...] = field(default=())

    @property
    def identical(self) -> bool:
        """True when the two indexes have the same paths, digests, and modes."""
        return not (self.added or self.removed or self.modified or self.renamed)


def build_index(root: str | os.PathLike[str], *, ignore: Sequence[str] = ()) -> DigestIndex:
    """Index every regular file under ``root`` that no ``ignore`` glob matches.

    ``root`` must be an existing directory.  Symbolic links are skipped.
    Raises ``DigestIndexError`` when ``root`` is not a directory or a file
    cannot be read.
    """
    if not isinstance(root, (str, os.PathLike)):
        raise TypeError("root must be a str or path-like object")
    globs = _check_globs(ignore)
    base = Path(root)
    if not base.is_dir():
        raise DigestIndexError("root is not an existing directory")

    def ignored(rel: str) -> bool:
        return any(fnmatch.fnmatchcase(rel, pattern) for pattern in globs)

    entries: list[FileEntry] = []
    for current, dirnames, filenames in os.walk(base, followlinks=False):
        here = Path(current)
        kept_dirs = []
        for name in sorted(dirnames):
            rel = (here / name).relative_to(base).as_posix()
            if not ignored(rel):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            full = here / name
            rel = full.relative_to(base).as_posix()
            if ignored(rel):
                continue
            try:
                st = os.lstat(full)
            except OSError as exc:
                raise DigestIndexError(f"cannot stat indexed file {rel!r}") from exc
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append(
                FileEntry(
                    path=rel,
                    sha256=_digest_file(full, rel),
                    mode=stat.S_IMODE(st.st_mode),
                )
            )
    return DigestIndex(tuple(sorted(entries, key=lambda e: e.path)))


def _digest_file(full: Path, rel: str) -> str:
    h = hashlib.sha256()
    try:
        with open(full, "rb") as handle:
            while chunk := handle.read(_CHUNK_SIZE):
                h.update(chunk)
    except OSError as exc:
        raise DigestIndexError(f"cannot read indexed file {rel!r}") from exc
    return h.hexdigest()


def _check_index(value: object, what: str) -> DigestIndex:
    if type(value) is not DigestIndex:
        raise TypeError(f"{what} must be a DigestIndex")
    return value


def diff_indexes(old: DigestIndex, new: DigestIndex, *, detect_renames: bool = True) -> IndexDiff:
    """Compare two indexes; ``old`` is the baseline and ``new`` the candidate.

    ``detect_renames`` must be a bool.  When true, each removed path is paired
    in sorted order with the first unpaired added path that has the same
    digest.  Paired paths are reported only in ``renamed``.
    """
    _check_index(old, "old")
    _check_index(new, "new")
    if type(detect_renames) is not bool:
        raise TypeError("detect_renames must be a bool")

    old_map = {e.path: e for e in old.entries}
    new_map = {e.path: e for e in new.entries}

    removed_paths = sorted(p for p in old_map if p not in new_map)
    added_paths = sorted(p for p in new_map if p not in old_map)

    modified: list[PathChange] = []
    for path in sorted(old_map.keys() & new_map.keys()):
        a, b = old_map[path], new_map[path]
        content = a.sha256 != b.sha256
        mode = a.mode != b.mode
        if content or mode:
            modified.append(PathChange(path, a, b, content, mode))

    renamed: list[RenamePair] = []
    if detect_renames:
        pending: dict[str, list[str]] = {}
        for path in added_paths:
            pending.setdefault(new_map[path].sha256, []).append(path)
        matched_old: set[str] = set()
        matched_new: set[str] = set()
        for old_path in removed_paths:
            candidates = pending.get(old_map[old_path].sha256)
            if not candidates:
                continue
            new_path = candidates.pop(0)
            matched_old.add(old_path)
            matched_new.add(new_path)
            renamed.append(
                RenamePair(
                    old_path=old_path,
                    new_path=new_path,
                    sha256=old_map[old_path].sha256,
                    old_mode=old_map[old_path].mode,
                    new_mode=new_map[new_path].mode,
                )
            )
        removed_paths = [p for p in removed_paths if p not in matched_old]
        added_paths = [p for p in added_paths if p not in matched_new]
        renamed.sort(key=lambda r: r.old_path)

    return IndexDiff(
        added=tuple(new_map[p] for p in added_paths),
        removed=tuple(old_map[p] for p in removed_paths),
        modified=tuple(modified),
        renamed=tuple(renamed),
    )


def find_mode_violations(index: DigestIndex, allowed_modes: Iterable[int]) -> tuple[FileEntry, ...]:
    """Return entries, sorted by path, whose mode is not in ``allowed_modes``.

    ``allowed_modes`` must be a non-empty iterable of permission-bit ints.
    """
    _check_index(index, "index")
    if isinstance(allowed_modes, (str, bytes)) or not isinstance(allowed_modes, Iterable):
        raise TypeError("allowed_modes must be an iterable of ints")
    allowed = {_check_mode(m, "allowed_modes item") for m in allowed_modes}
    if not allowed:
        raise DigestIndexError("allowed_modes must not be empty")
    return tuple(e for e in index.entries if e.mode not in allowed)
